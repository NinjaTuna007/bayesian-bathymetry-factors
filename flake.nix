{
  description = "SSS bathymetry: Python env for PingDSP 3DSS (pingdspinger) Örebro data";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        # allowUnfree for the CUDA libraries behind jax-cuda13-plugin. cudaSupport stays off
        # globally so opencv & co. aren't rebuilt with CUDA; only JAX gets the GPU plugin.
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
          # Quadro RTX 6000 (Turing). Without this, NCCL (needed by the JAX GPU plugin) is
          # compiled from source for every GPU architecture, which takes hours.
          config.cudaCapabilities = [ "7.5" ];
        };
        # scikit-sparse (CHOLMOD) is not in nixpkgs; build it against nixpkgs' SuiteSparse.
        scikit-sparse = ps: ps.buildPythonPackage rec {
          pname = "scikit-sparse";
          version = "0.5.1";
          pyproject = true;
          src = ps.fetchPypi {
            pname = "scikit_sparse";
            inherit version;
            hash = "sha256-St7OPzeKyRhdF7qTSC6hm6h+VbEIjThfDCS8qJhK/Ag=";
          };
          build-system = with ps; [ setuptools wheel cython numpy ];
          buildInputs = [ pkgs.suitesparse ];
          dependencies = with ps; [ numpy scipy packaging ];
          env = {
            SUITESPARSE_INCLUDE_DIR = "${pkgs.lib.getDev pkgs.suitesparse}/include/suitesparse";
            SUITESPARSE_LIBRARY_DIR = "${pkgs.lib.getLib pkgs.suitesparse}/lib";
          };
          doCheck = false;
          pythonImportsCheck = [ "sksparse.cholmod" ];
        };
        # GTSAM (factor graphs, `bbf_gtsam`) is not in nixpkgs; take the PyPI wheel and patch its ELF files. The wheel
        # pinned here is for CPython 3.14 on x86_64 Linux only: elsewhere, refuse with a message instead of a broken build.
        gtsam = ps:
          assert pkgs.lib.assertMsg (system == "x86_64-linux")
            "flake.nix: the gtsam wheel is x86_64-linux only; pin the wheel for ${system}";
          assert pkgs.lib.assertMsg (ps.python.pythonVersion == "3.14")
            "flake.nix: the gtsam wheel is cp314; nixpkgs' python3 is ${ps.python.pythonVersion}, pin the matching wheel";
          ps.buildPythonPackage rec {
            pname = "gtsam";
            version = "4.3.0";
            format = "wheel";
            src = pkgs.fetchurl {
              url = "https://files.pythonhosted.org/packages/0d/92/75dad2ea19448d0189d13568d200370a98ae5e344f5e487e6340eada5f24/gtsam-4.3.0-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl";
              sha256 = "fe92f984580ecb04eb0c41a0f9626fbb8993d490b0fca1a8d5e57a6a7677d5c3";
            };
            nativeBuildInputs = [ pkgs.autoPatchelfHook ];
            buildInputs = [ pkgs.stdenv.cc.cc.lib ];
            dependencies = with ps; [ numpy ];
            pythonRemoveDeps = [ "pytest" ];  # a test-only requirement the wheel lists as a runtime one
            pythonImportsCheck = [ "gtsam" ];
          };
        python = pkgs.python3.withPackages (ps: with ps; [
          # core (pyproject.toml dependencies)
          numpy
          scipy
          # autodiff over the depths, GPU via the CUDA 13 PJRT plugin
          jax
          jaxlib
          jax-cuda13-plugin
          # sparse Cholesky for the Gauss-Newton steps and the Laplace samples
          (scikit-sparse ps)
          # the factor graph of the GTSAM driver (`bbf_gtsam`)
          (gtsam ps)
          # pingdspinger rosbag2 (.mcap) decoding without ROS (schemas are embedded in the bags), and the map projection
          rosbags
          pyproj
          # scripts: figures, bag metadata
          matplotlib
          pyyaml
          # notebooks
          ipykernel
          jupyterlab
          # tests, in parallel with pytest -n
          pytest
          pytest-xdist
        ]);
      in
      {
        devShells.default = pkgs.mkShell {
          packages = [ python pkgs.ruff pkgs.pyright ];
        };
      });
}
