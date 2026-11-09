use std::marker::PhantomData;

use super::flow::Scoped;
use super::ir::{Allocation, Expression, Role, Space, Transfer};
use super::{Element, Result, Scope, Tile, error};

/// An immutable whole VMEM input. Copies share read access to one allocation.
#[derive(Clone, Copy)]
pub struct Input<'k, T: Element, const R: usize, const C: usize> {
    scope: &'k Scope<'k>,
    allocation: usize,
    element: PhantomData<T>,
}
/// A write-only whole VMEM output, initialized through [`Self::store`].
pub struct Output<'k, T: Element, const R: usize, const C: usize> {
    scope: &'k Scope<'k>,
    allocation: usize,
    element: PhantomData<T>,
}
/// An owned VMEM scratch buffer. Its contents are checked before load/copy-out.
pub struct Buffer<'k, T: Element, const R: usize, const C: usize> {
    scope: &'k Scope<'k>,
    allocation: usize,
    element: PhantomData<T>,
}
/// An immutable HBM input; vectors require an explicit incoming DMA.
#[derive(Clone, Copy)]
pub struct HbmInput<'k, T: Element, const R: usize, const C: usize> {
    scope: &'k Scope<'k>,
    allocation: usize,
    element: PhantomData<T>,
}
/// An exclusive HBM output; an outgoing DMA borrows it until wait.
pub struct HbmOutput<'k, T: Element, const R: usize, const C: usize> {
    scope: &'k Scope<'k>,
    allocation: usize,
    element: PhantomData<T>,
}
/// An owned local DMA semaphore. It moves into a transfer and returns on wait.
pub struct Semaphore<'k> {
    scope: &'k Scope<'k>,
    allocation: usize,
}

enum Access<'k, 'a, T: Element, const R: usize, const C: usize> {
    Read(&'a HbmInput<'k, T, R, C>),
    Write(&'a mut HbmOutput<'k, T, R, C>),
}
/// An in-flight IR transfer, owning the buffer/semaphore and retaining the HBM
/// borrow. Dropping/forgetting it does not complete the graph's pending DMA.
#[must_use = "record a wait before returning from the build scope"]
pub struct Dma<'k, 'a, T: Element, const R: usize, const C: usize> {
    buffer: Buffer<'k, T, R, C>,
    semaphore: Semaphore<'k>,
    transfer: usize,
    access: Access<'k, 'a, T, R, C>,
}

impl<'k> Scope<'k> {
    fn allocate<T: Element, const R: usize, const C: usize>(
        &self,
        role: Role,
        space: Space,
    ) -> Result<usize> {
        let spec = crate::__private::tensor_spec::<T>(R, C)?;
        Ok(self.graph.borrow_mut().allocate(Allocation {
            spec: Some(spec),
            space,
            role,
            initialized: role == Role::Input,
        }))
    }
    /// Declare the next immutable whole VMEM input.
    pub fn input<T: Element, const R: usize, const C: usize>(
        &'k self,
    ) -> Result<Input<'k, T, R, C>> {
        Ok(Input {
            scope: self,
            allocation: self.allocate::<T, R, C>(Role::Input, Space::Vmem)?,
            element: PhantomData,
        })
    }
    /// Declare the next whole VMEM output. Every output must be written.
    pub fn output<T: Element, const R: usize, const C: usize>(
        &'k self,
    ) -> Result<Output<'k, T, R, C>> {
        Ok(Output {
            scope: self,
            allocation: self.allocate::<T, R, C>(Role::Output, Space::Vmem)?,
            element: PhantomData,
        })
    }
    /// Declare the next immutable HBM input.
    pub fn hbm_input<T: Element, const R: usize, const C: usize>(
        &'k self,
    ) -> Result<HbmInput<'k, T, R, C>> {
        Ok(HbmInput {
            scope: self,
            allocation: self.allocate::<T, R, C>(Role::Input, Space::Hbm)?,
            element: PhantomData,
        })
    }
    /// Declare the next HBM output. A completed outgoing DMA initializes it.
    pub fn hbm_output<T: Element, const R: usize, const C: usize>(
        &'k self,
    ) -> Result<HbmOutput<'k, T, R, C>> {
        Ok(HbmOutput {
            scope: self,
            allocation: self.allocate::<T, R, C>(Role::Output, Space::Hbm)?,
            element: PhantomData,
        })
    }
    /// Allocate an uninitialized owned VMEM scratch tile.
    pub fn vmem<T: Element, const R: usize, const C: usize>(
        &'k self,
    ) -> Result<Buffer<'k, T, R, C>> {
        Ok(Buffer {
            scope: self,
            allocation: self.allocate::<T, R, C>(Role::Scratch, Space::Vmem)?,
            element: PhantomData,
        })
    }
    /// Allocate an owned DMA semaphore.
    pub fn semaphore(&'k self) -> Semaphore<'k> {
        let allocation = self.graph.borrow_mut().allocate(Allocation {
            spec: None,
            space: Space::Semaphore,
            role: Role::Scratch,
            initialized: false,
        });
        Semaphore { scope: self, allocation }
    }
    /// Record an incoming transfer. The destination and semaphore are consumed;
    /// reading from the shared HBM source remains allowed.
    pub fn copy_in<'a, T: Element, const R: usize, const C: usize>(
        &'k self,
        source: &'a HbmInput<'k, T, R, C>,
        buffer: Buffer<'k, T, R, C>,
        semaphore: Semaphore<'k>,
    ) -> Result<Dma<'k, 'a, T, R, C>> {
        self.same(source.scope)?;
        self.same(buffer.scope)?;
        self.same(semaphore.scope)?;
        let transfer = self.graph.borrow_mut().start(Transfer {
            hbm: source.allocation,
            buffer: buffer.allocation,
            semaphore: semaphore.allocation,
            incoming: true,
        });
        Ok(Dma { buffer, semaphore, transfer, access: Access::Read(source) })
    }
    /// Record an outgoing transfer, consuming buffer/semaphore and exclusively
    /// borrowing the HBM output until the DMA is waited for.
    pub fn copy_out<'a, T: Element, const R: usize, const C: usize>(
        &'k self,
        buffer: Buffer<'k, T, R, C>,
        destination: &'a mut HbmOutput<'k, T, R, C>,
        semaphore: Semaphore<'k>,
    ) -> Result<Dma<'k, 'a, T, R, C>> {
        self.same(destination.scope)?;
        self.same(buffer.scope)?;
        self.same(semaphore.scope)?;
        buffer.initialized()?;
        let transfer = self.graph.borrow_mut().start(Transfer {
            hbm: destination.allocation,
            buffer: buffer.allocation,
            semaphore: semaphore.allocation,
            incoming: false,
        });
        Ok(Dma { buffer, semaphore, transfer, access: Access::Write(destination) })
    }
}

impl<'k, T: Element, const R: usize, const C: usize> Input<'k, T, R, C> {
    /// Record a complete vector load of this initialized immutable input.
    pub fn load(&self) -> Tile<'k, T, R, C> {
        Tile::new(
            self.scope,
            self.scope.graph.borrow_mut().value(Expression::Load(self.allocation)),
        )
    }
}
impl<'k, T: Element, const R: usize, const C: usize> Output<'k, T, R, C> {
    /// Write the entire output. Requires an exclusive borrow of the capability.
    pub fn store(&mut self, value: Tile<'k, T, R, C>) -> Result<()> {
        self.scope.same(value.scope)?;
        self.scope.graph.borrow_mut().store(self.allocation, value.value)
    }
}
impl<'k, T: Element, const R: usize, const C: usize> Buffer<'k, T, R, C> {
    fn initialized(&self) -> Result<()> {
        if self.scope.graph.borrow().allocations.get(self.allocation).is_some_and(|a| a.initialized)
        {
            Ok(())
        } else {
            Err(error("VMEM scratch must be initialized before reading"))
        }
    }
    /// Read a whole scratch tile, or return an error if it is uninitialized.
    pub fn load(&self) -> Result<Tile<'k, T, R, C>> {
        self.initialized()?;
        Ok(Tile::new(
            self.scope,
            self.scope.graph.borrow_mut().value(Expression::Load(self.allocation)),
        ))
    }
    /// Initialize or replace the whole scratch tile.
    pub fn store(&mut self, value: Tile<'k, T, R, C>) -> Result<()> {
        self.scope.same(value.scope)?;
        self.scope.graph.borrow_mut().store(self.allocation, value.value)
    }
}
impl<'k, T: Element, const R: usize, const C: usize> Dma<'k, '_, T, R, C> {
    /// Record completion of this transfer and recover its resources. This is
    /// a device wait in the resulting program, not a CPU transfer or Drop hook.
    pub fn wait(self) -> Result<(Buffer<'k, T, R, C>, Semaphore<'k>)> {
        let scope = self.buffer.scope;
        match self.access {
            Access::Read(source) => scope.same(source.scope)?,
            Access::Write(destination) => scope.same(destination.scope)?,
        }
        scope.graph.borrow_mut().wait(self.transfer)?;
        Ok((self.buffer, self.semaphore))
    }
}

/// Records an incoming transfer, as [`Scope::copy_in`] does.
pub fn copy_in<'k, 'a, T: Element, const R: usize, const C: usize>(
    source: &'a HbmInput<'k, T, R, C>,
    buffer: Buffer<'k, T, R, C>,
    semaphore: Semaphore<'k>,
) -> Result<Dma<'k, 'a, T, R, C>> {
    let scope = buffer.scope;
    scope.copy_in(source, buffer, semaphore)
}

/// Records an outgoing transfer, as [`Scope::copy_out`] does.
pub fn copy_out<'k, 'a, T: Element, const R: usize, const C: usize>(
    buffer: Buffer<'k, T, R, C>,
    destination: &'a mut HbmOutput<'k, T, R, C>,
    semaphore: Semaphore<'k>,
) -> Result<Dma<'k, 'a, T, R, C>> {
    let scope = buffer.scope;
    scope.copy_out(buffer, destination, semaphore)
}

macro_rules! scoped {
    ($($name:ident),+) => {$(
        impl<'k, T: Element, const R: usize, const C: usize> Scoped<'k> for $name<'k, T, R, C> {
            fn scope(&self) -> Option<&'k Scope<'k>> {
                Some(self.scope)
            }
        }
    )+};
}
scoped!(Input, Output, Buffer, HbmInput, HbmOutput);
impl<'k> Scoped<'k> for Semaphore<'k> {
    fn scope(&self) -> Option<&'k Scope<'k>> {
        Some(self.scope)
    }
}
