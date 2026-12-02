{
  description = "quiddity / marrow — Full-CUDA-Rust developmental intelligence framework (RTX 3060 SM 8.6, CUDA 13.5, no nvcc)";

  inputs = {
    nixpkgs.url = "nixpkgs";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      cuda = pkgs.cudaPackages_13_5;
      cudaLibs = [
        cuda.cuda_nvrtc.lib
        cuda.libcublas.lib
        cuda.cudnn.lib
        cuda.cuda_cudart
        cuda.libcurand.lib
      ];
      cudaLibPath = pkgs.lib.strings.makeLibraryPath cudaLibs;
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        name = "marrow-cuda135-rust";
        packages = [
          pkgs.rustc
          pkgs.cargo
          pkgs.lld
          pkgs.cargo-deny
          pkgs.cargo-audit
          pkgs.git
          pkgs.pkg-config
          pkgs.libseccomp
        ] ++ [
          cuda.cuda_nvrtc
          cuda.cuda_cudart
          cuda.cuda_crt
          cuda.libcublas
          cuda.cudnn
          cuda.cccl
          cuda.nvtx
        ];

        env = {
          CUDARC_CUDA_VERSION = "13040";
          CUBLAS_WORKSPACE_CONFIG = ":4096:8";
          TOKENIZERS_PARALLELISM = "false";
          LD_LIBRARY_PATH = "/run/opengl-driver/lib:${cudaLibPath}";
        };

        shellHook = ''
          export NIX_LDFLAGS="$(printf '%s' "$NIX_LDFLAGS" | sed -E 's|-rpath .*outputs/out/lib||')"
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${cudaLibPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export CUDARC_CUDA_VERSION="13040"
          export CUBLAS_WORKSPACE_CONFIG=":4096:8"
        '';
      };

      checks.${system} = {
        deny-config = pkgs.runCommand "marrow-deny-config-check" { } ''
          test -f ${./deny.toml}
          test -f ${./Cargo.toml}
          touch $out
        '';
      };
    };
}
