# WebBiss CUDA

A native DVB-CSA1 control-word search tool for MPEG transport streams. The CUDA
kernel bitslices both the block and stream ciphers. A CPU reference checks
candidates against multiple PES samples before reporting a match.

Use it on recordings you own or are authorised to analyse.

## Build

Use CMake 3.24 or newer, a C++17 host compiler, and a CUDA toolkit with
`nvcc` on `PATH` and support for compute capability 8.9.

```sh
cmake -S . -B build
cmake --build build --parallel
```

## Usage

Replace the PID with the stream you are analysing.

```sh
./build/webbiss_cuda inspect sample.ts
./build/webbiss_cuda samples sample.ts --pid 0x0100 --at 50% --count 4
./build/webbiss_cuda selftest
./build/webbiss_cuda search sample.ts --pid 0x0100 --checkpoint sample.ctk --resume
./build/webbiss_cuda verify sample.ts --pid 0x0100 --key 001122334455
./build/webbiss_cuda decrypt sample.ts --pid 0x0100 --key 001122334455 --out clear.ts
```

Search defaults to the full 48-bit BISS key space. `--start` and `--end`
select a half-open interval rounded outward to 32-key groups. The default
`--prefix auto` learns the first four PES plaintext bytes from a clear stream
of the same type. Use `--prefix` with up to four comma-separated eight-digit
hex prefixes to supply them directly.

Use `--checkpoint FILE` to save completed chunks. Add `--resume` to load a
compatible checkpoint on rerun.

## License

Derived from WebBiss and distributed under GPL-3.0-or-later. See [LICENSE](LICENSE).
