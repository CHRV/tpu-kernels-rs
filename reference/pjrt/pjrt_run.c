// Minimal PJRT C API probe: load libtpu, compile a StableHLO text module that
// wraps a hand-written Mosaic kernel (tpu_custom_call), run it on 2 f32[8,128]
// inputs and print the result. No Python involved.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pjrt_c_api.h"

static const PJRT_Api* api;

static void check(PJRT_Error* err, const char* what) {
  if (!err) return;
  PJRT_Error_Message_Args m = {.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE, .error = err};
  api->PJRT_Error_Message(&m);
  fprintf(stderr, "%s failed: %.*s\n", what, (int)m.message_size, m.message);
  exit(1);
}

static void await_event(PJRT_Event* ev, const char* what) {
  if (!ev) return;
  PJRT_Event_Await_Args a = {.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE, .event = ev};
  check(api->PJRT_Event_Await(&a), what);
}

static char* read_file(const char* path, size_t* size) {
  FILE* f = fopen(path, "rb");
  if (!f) { perror(path); exit(1); }
  fseek(f, 0, SEEK_END);
  *size = ftell(f);
  fseek(f, 0, SEEK_SET);
  char* buf = malloc(*size + 1);
  fread(buf, 1, *size, f);
  buf[*size] = 0;
  fclose(f);
  return buf;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s libtpu.so module.stablehlo.mlir [compile_options.pb]\n", argv[0]);
    return 2;
  }
  void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
  const PJRT_Api* (*get_api)(void) = (const PJRT_Api* (*)(void))dlsym(lib, "GetPjrtApi");
  if (!get_api) { fprintf(stderr, "dlsym GetPjrtApi: %s\n", dlerror()); return 1; }
  api = get_api();
  printf("plugin PJRT API %d.%d (header %d.%d)\n", api->pjrt_api_version.major_version,
         api->pjrt_api_version.minor_version, PJRT_API_MAJOR, PJRT_API_MINOR);

  PJRT_Plugin_Initialize_Args init = {.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE};
  check(api->PJRT_Plugin_Initialize(&init), "Plugin_Initialize");

  PJRT_Client_Create_Args cc = {.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE};
  check(api->PJRT_Client_Create(&cc), "Client_Create");
  PJRT_Client* client = cc.client;

  PJRT_Client_AddressableDevices_Args ad = {
      .struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE, .client = client};
  check(api->PJRT_Client_AddressableDevices(&ad), "AddressableDevices");
  printf("addressable devices: %zu\n", ad.num_addressable_devices);
  PJRT_Device* dev = ad.addressable_devices[0];

  size_t code_size, opts_size = 0;
  char* code = read_file(argv[2], &code_size);
  char* opts = argc > 3 ? read_file(argv[3], &opts_size) : "";
  PJRT_Program prog = {.struct_size = PJRT_Program_STRUCT_SIZE,
                       .code = code, .code_size = code_size,
                       .format = "mlir", .format_size = 4};
  PJRT_Client_Compile_Args comp = {.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE,
                                   .client = client, .program = &prog,
                                   .compile_options = opts, .compile_options_size = opts_size};
  check(api->PJRT_Client_Compile(&comp), "Client_Compile");
  printf("compiled\n");

  enum { R = 8, C = 128, N = R * C };
  static float x[N], y[N], out[N];
  for (int i = 0; i < N; i++) { x[i] = (float)i; y[i] = 3.0f; }
  int64_t dims[2] = {R, C};
  PJRT_Buffer* args[2];
  float* hosts[2] = {x, y};
  for (int i = 0; i < 2; i++) {
    PJRT_Client_BufferFromHostBuffer_Args b = {
        .struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE,
        .client = client, .data = hosts[i], .type = PJRT_Buffer_Type_F32,
        .dims = dims, .num_dims = 2,
        .host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes,
        .device = dev};
    check(api->PJRT_Client_BufferFromHostBuffer(&b), "BufferFromHostBuffer");
    await_event(b.done_with_host_buffer, "host transfer");
    args[i] = b.buffer;
  }

  PJRT_ExecuteOptions eo = {.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE};
  PJRT_Buffer* const* arg_lists[1] = {args};
  PJRT_Buffer* outputs[1] = {0};
  PJRT_Buffer** out_lists[1] = {outputs};
  PJRT_Event* done[1] = {0};
  PJRT_LoadedExecutable_Execute_Args ex = {
      .struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE,
      .executable = comp.executable, .options = &eo,
      .argument_lists = arg_lists, .num_devices = 1, .num_args = 2,
      .output_lists = out_lists, .device_complete_events = done};
  check(api->PJRT_LoadedExecutable_Execute(&ex), "Execute");
  await_event(done[0], "execution");

  PJRT_Buffer_ToHostBuffer_Args th = {.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE,
                                      .src = outputs[0], .dst = out, .dst_size = sizeof(out)};
  check(api->PJRT_Buffer_ToHostBuffer(&th), "ToHostBuffer");
  await_event(th.event, "device->host");

  double max_err = 0;
  for (int i = 0; i < N; i++) {
    double e = out[i] - x[i] * y[i];
    if (e < 0) e = -e;
    if (e > max_err) max_err = e;
  }
  printf("out[0..4] = %g %g %g %g  max|out - x*y| = %g\n", out[0], out[1], out[2], out[3], max_err);
  return max_err == 0 ? 0 : 1;
}
