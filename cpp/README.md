# aeronav_core

C++17 grid A* core for AeroNav (8-connected A*, supercover line of sight, string-pulling smoothing) with pybind11 bindings.

- `include/aeronav/grid_astar.hpp`, `src/grid_astar.cpp` - the library
- `src/bindings.cpp` - `import aeronav_core`
- `tests/` - GoogleTest suite (`ctest`)
- `bench/` - native micro-benchmark
- `python/aeronav_core.pyi` - type stub (a copy lives in `backend/stubs/` and a test keeps them identical)

Build and benchmark instructions are in the repository README ("C++ Core"); design notes are in `docs/ARCHITECTURE_TRADEOFFS.md` section 6.
