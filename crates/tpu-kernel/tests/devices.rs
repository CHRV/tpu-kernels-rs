//! Meshes, peers and the remote-DMA all-reduce at build time.

use tpu_kernel::{
    AllReduce, AllReduceStrategy, DType, IdSource, Ix, Kernel, KernelError, Mesh, OperandSpec,
    ScratchSpec,
};
use tpu_types::spec;

#[test]
fn mesh_coordinates_are_row_major() {
    let mesh = Mesh::new([("dp", 2), ("tp", 4)]).unwrap();
    assert_eq!(mesh.devices(), 8);
    assert_eq!(mesh.strides(), vec![4, 1]);
    assert_eq!(mesh.axis_size("tp").unwrap(), 4);
    for device in 0..8 {
        let at = mesh.coordinates(device).unwrap();
        assert_eq!(at, vec![device / 4, device % 4]);
        assert_eq!(mesh.device(&at).unwrap(), device);
    }
    assert!(mesh.device(&[2, 0]).is_err());
    assert!(mesh.coordinates(8).is_err());
}

#[test]
fn malformed_meshes_and_peers_are_rejected() {
    assert!(Mesh::new(Vec::<(&str, i64)>::new()).is_err());
    assert!(Mesh::new([("x", 0)]).is_err());
    assert!(Mesh::new([("x", 2), ("x", 4)]).is_err());
    let mesh = Mesh::new([("dp", 2), ("tp", 4)]).unwrap();
    assert!(mesh.along("pp", 1).is_err());
    assert!(mesh.at([1]).is_err());
    assert!(mesh.with([("tp", 1), ("tp", 2)]).is_err());
    assert!(mesh.at([1, 2]).is_ok());
}

#[test]
fn reading_the_device_id_does_not_communicate() {
    let mesh = Mesh::new([("x", 4)]).unwrap();
    let kernel = Kernel::builder("ids")
        .output(OperandSpec::vmem(spec::f32([8, 128])))
        .build(|k, args| {
            let out = args.output(0)?;
            let me = k.axis_index(&mesh, "x")?;
            let zeros = k.zeros_like(&out)?;
            let tile = k.broadcast(me, zeros)?;
            k.store(&out, tile)
        })
        .unwrap();
    assert!(!kernel.has_communication());
}

#[test]
fn remote_copies_between_vmem_and_hbm_build() {
    let mesh = Mesh::new([("dp", 2), ("tp", 4)]).unwrap();
    let t = spec::f32([8, 128]);
    let kernel = Kernel::builder("vmem_remote")
        .collective_id(0)
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::hbm(t.clone()))
        .scratch(ScratchSpec::Vmem(spec::f32([2, 8, 128])))
        .scratch(ScratchSpec::DmaSemaphoreGrid(vec![4]))
        .build(|k, args| {
            let (x, out) = (args.input(0)?, args.hbm_output(0)?);
            let slots = args.take_vmem(0)?;
            let sems = args.take_dma_semaphore_grid(1)?;
            let tp = k.axis_index(&mesh, "tp")?;
            let barrier = k.barrier_semaphore()?;
            k.signal_remote(barrier, 1, mesh.with([("dp", 1), ("tp", 0)])?);
            k.wait_signal(barrier, 1);
            let (send, receive) = (
                k.dma_semaphore_grid_at(&sems, &[0.into()])?,
                k.dma_semaphore_grid_at(&sems, &[1.into()])?,
            );
            // VMEM input to a slot of the peer's scratch.
            let to_slot =
                k.copy_remote(x, slots.at([Ix::at(1)]), send, receive, mesh.at([0, 3])?)?;
            let (send, receive) = (
                k.dma_semaphore_grid_at(&sems, &[2.into()])?,
                k.dma_semaphore_grid_at(&sems, &[3.into()])?,
            );
            // VMEM input to the peer's HBM output, by logical id.
            let peer = k.logical_id(mesh.along("tp", tp)?);
            let to_hbm = k.copy_remote(x, out, send, receive, peer)?;
            let _ = k.wait_remote(to_slot);
            let _ = k.wait_remote(to_hbm);
            Ok(())
        })
        .unwrap();
    assert!(kernel.has_communication());
    assert_eq!(kernel.collective_id(), Some(0));
}

#[test]
fn remote_copies_check_shapes() {
    let result = Kernel::builder("mismatch")
        .collective_id(0)
        .input(OperandSpec::hbm(spec::f32([8, 128])))
        .output(OperandSpec::hbm(spec::f32([16, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (x, out) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let (send, receive) = (args.take_semaphore(0)?, args.take_semaphore(1)?);
            let copy = k.copy_remote(x, out, send, receive, 1)?;
            let _ = k.wait_remote(copy);
            Ok(())
        });
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

/// The error of a handle taken twice, distinct from the one under test.
fn taken() -> KernelError {
    KernelError::Operand("handle already taken".to_owned())
}

#[test]
fn remote_copies_are_waited_for_where_they_started() {
    let result = Kernel::builder("swap")
        .collective_id(0)
        .input(OperandSpec::hbm(spec::f32([8, 128])))
        .output(OperandSpec::hbm(spec::f32([8, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (x, out) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let (send, receive) = (args.take_semaphore(0)?, args.take_semaphore(1)?);
            let mut spare = Some((args.take_semaphore(2)?, args.take_semaphore(3)?));
            let mut pending = Some(k.copy_remote(x, out, send, receive, 1)?);
            let me = k.device_id();
            let even = k.eq(me, 0);
            k.when(even, |k| {
                let dma = pending.take().ok_or_else(taken)?;
                let _ = k.wait_remote(dma);
                let (send, receive) = spare.take().ok_or_else(taken)?;
                pending = Some(k.copy_remote(x, out, send, receive, 1)?);
                Ok(())
            })?;
            if let Some(dma) = pending {
                let _ = k.wait_remote(dma);
            }
            Ok(())
        });
    assert!(matches!(result, Err(KernelError::DmaCrossesRegion)), "{:?}", result.err());
}

#[test]
fn all_reduce_kernels_build() {
    let plain = AllReduce::new(8, 16, 5120).kernel().unwrap();
    assert!(plain.has_communication());
    assert_eq!(plain.collective_id(), Some(0));
    assert_eq!(plain.inputs().len(), 1);
    assert_eq!(plain.vmem_limit(), None);

    let residual = AllReduce::new(8, 128, 5120)
        .strategy(AllReduceStrategy::OneShot)
        .residual(DType::BF16)
        .kernel()
        .unwrap();
    assert_eq!(residual.inputs().len(), 2);
    assert_eq!(residual.outputs()[0].array, spec::bf16([128, 5120]));
    // 8 slots of 2.5 MiB do not fit libtpu's default scoped VMEM.
    assert!(residual.vmem_limit().is_some());

    let told = AllReduce::new(4, 8, 256).id_source(IdSource::Input).kernel().unwrap();
    assert_eq!(told.inputs()[0].array, spec::s32([1]));

    let alone = AllReduce::new(1, 16, 128).kernel().unwrap();
    assert!(!alone.has_communication());
    assert_eq!(alone.collective_id(), None);

    for rows in [16, 128] {
        let two_shot = AllReduce::new(8, rows, 5120)
            .strategy(AllReduceStrategy::TwoShot)
            .residual(DType::BF16)
            .kernel()
            .unwrap();
        assert!(two_shot.has_communication());
        assert_eq!(two_shot.outputs()[0].array, spec::bf16([rows, 5120]));
    }
    let alone = AllReduce::new(1, 8, 256).strategy(AllReduceStrategy::TwoShot).kernel().unwrap();
    assert!(!alone.has_communication());
}

#[test]
fn the_ring_is_the_default_where_the_width_allows_it() {
    let reduce = AllReduce::new(8, 16, 5120);
    assert_eq!(reduce.effective_strategy(), AllReduceStrategy::Ring);
    // 5000 columns do not cut in 8 blocks of whole tiles.
    assert_eq!(AllReduce::new(8, 16, 5000).effective_strategy(), AllReduceStrategy::OneShot);
    assert_eq!(AllReduce::new(4, 8, 256).effective_strategy(), AllReduceStrategy::OneShot);
}

#[test]
fn ring_kernels_build() {
    for rows in [16, 128] {
        for residual in [None, Some(DType::BF16), Some(DType::F32)] {
            let mut reduce = AllReduce::new(8, rows, 5120);
            if let Some(dtype) = residual {
                reduce = reduce.residual(dtype);
            }
            let kernel = reduce.kernel().unwrap();
            assert!(kernel.has_communication());
            assert_eq!(kernel.collective_id(), Some(0));
            assert!(kernel.name().ends_with("_ring"));
            assert_eq!(kernel.vmem_limit(), None);
        }
    }
    let variants = [
        AllReduce::new(8, 128, 5120).both_ways(false),
        AllReduce::new(8, 128, 5120).row_chunks(1),
        AllReduce::new(8, 128, 5120).row_chunks(16),
        AllReduce::new(8, 16, 5120).ring_order(vec![0, 1, 2, 5, 6, 7, 4, 3]),
        AllReduce::new(8, 16, 5120).id_source(IdSource::Input),
        AllReduce::new(2, 16, 256),
        AllReduce::new(3, 16, 384),
        AllReduce::new(8, 16, 1024),
    ];
    for reduce in variants {
        assert!(reduce.kernel().is_ok(), "{reduce:?}");
    }
    let alone = AllReduce::new(1, 16, 128).kernel().unwrap();
    assert!(!alone.has_communication());
}

#[test]
fn ring_rejects_bad_settings() {
    // Not a permutation of the devices.
    assert!(AllReduce::new(4, 16, 512).ring_order(vec![0, 1, 1, 2]).kernel().is_err());
    assert!(AllReduce::new(4, 16, 512).ring_order(vec![0, 1, 2]).kernel().is_err());
    // Chunks of 12 rows, or of 8 rows of a bf16 result, are not whole tiles.
    assert!(AllReduce::new(8, 48, 5120).row_chunks(4).kernel().is_err());
    assert!(AllReduce::new(8, 32, 5120).residual(DType::BF16).row_chunks(4).kernel().is_err());
    assert!(AllReduce::new(8, 32, 5120).row_chunks(4).kernel().is_ok());
    // A block of one tile cannot be cut in two.
    assert!(AllReduce::new(8, 16, 1024).both_ways(true).kernel().is_err());
    assert!(AllReduce::new(3, 16, 5120).strategy(AllReduceStrategy::Ring).kernel().is_err());
}

#[test]
fn ring_order_of_the_additions() {
    let order = |reduce: &AllReduce| reduce.addition_order();
    // Devices 0..8 in core order everywhere, for the strategies that wait
    // for all of them.
    let one_shot = AllReduce::new(8, 16, 5120).strategy(AllReduceStrategy::OneShot);
    assert_eq!(order(&one_shot), vec![(0..5120, (0..8).collect::<Vec<i64>>())]);

    // Both ways: each 640-column block has 384 columns going up the ring and
    // 256 going down, block `b` starting with device `b`.
    let ring = order(&AllReduce::new(8, 16, 5120));
    assert_eq!(ring.len(), 16);
    assert_eq!(ring[0], (0..384, vec![0, 1, 2, 3, 4, 5, 6, 7]));
    assert_eq!(ring[1], (384..640, vec![0, 7, 6, 5, 4, 3, 2, 1]));
    assert_eq!(ring[2], (640..1024, vec![1, 2, 3, 4, 5, 6, 7, 0]));
    let mut covered: Vec<i64> = ring.iter().flat_map(|(columns, _)| columns.clone()).collect();
    covered.sort_unstable();
    assert_eq!(covered, (0..5120).collect::<Vec<_>>());
    for (_, devices) in &ring {
        let mut sorted = devices.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..8).collect::<Vec<_>>());
    }

    // Another ring: block `b` starts with the device at ring position `b`.
    let snake = vec![0, 1, 2, 5, 6, 7, 4, 3];
    let ring = order(&AllReduce::new(8, 16, 5120).both_ways(false).ring_order(snake.clone()));
    assert_eq!(ring.len(), 8);
    assert_eq!(ring[0], (0..640, snake.clone()));
    assert_eq!(ring[3], (1920..2560, vec![5, 6, 7, 4, 3, 0, 1, 2]));
}

#[test]
fn all_reduce_rejects_bad_shapes() {
    assert!(AllReduce::new(8, 12, 5120).kernel().is_err());
    assert!(AllReduce::new(8, 8, 5000).kernel().is_err());
    assert!(AllReduce::new(8, 8, 5120).residual(DType::BF16).kernel().is_err());
    assert!(AllReduce::new(8, 16, 5120).residual(DType::S32).kernel().is_err());
    assert!(AllReduce::new(0, 16, 5120).kernel().is_err());
    // Two shots split the width in blocks of whole tiles, one per device.
    assert!(AllReduce::new(3, 16, 5120).strategy(AllReduceStrategy::TwoShot).kernel().is_err());
}
