{
  description = "quiddity — marrow full-CUDA Rust engine + haec-harness Rune UI (CUDA 13.5, no nvcc)";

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
      lib = pkgs.lib;
      cuda = pkgs.cudaPackages_13_5;
      # Qwen4-9B-Preview requires qwen4exp support (llama.cpp b12973+).
      # Pin the official b12973 Vulkan build (commit 59b7165) and patch its
      # Ubuntu dependencies for NixOS; the archive's $ORIGIN RUNPATH keeps the
      # bundled llama/ggml shared libraries beside llama-server.
      llamaCpp = pkgs.stdenv.mkDerivation {
        pname = "llama-cpp-qwen4exp";
        version = "12973";
        src = pkgs.fetchurl {
          url = "https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-ubuntu-vulkan-x64.tar.gz";
          hash = "sha256-qtvE/cDqf+pO1hN2j6Il+P4nQrbYXDz7g2OodIsil/o=";
        };
        sourceRoot = "llama-b12973";
        nativeBuildInputs = [ pkgs.autoPatchelfHook ];
        buildInputs = [ pkgs.stdenv.cc.cc.lib pkgs.openssl pkgs.vulkan-loader ];
        installPhase = ''
          runHook preInstall
          mkdir -p "$out/bin"
          cp -a ./* "$out/bin/"
          runHook postInstall
        '';
      };

      # Runtime-loaded by cudarc (dlopen), so they only need to be on LD_LIBRARY_PATH.
      cudaLibs = [
        cuda.cuda_nvrtc.lib
        cuda.libcublas.lib
        cuda.cudnn.lib
        cuda.cuda_cudart
        cuda.libcurand.lib
      ];
      cudaPackages = [
        cuda.cuda_nvrtc
        cuda.cuda_cudart
        cuda.cuda_crt
        cuda.libcublas
        cuda.cudnn
        cuda.cccl
        cuda.nvtx
      ];
      # Rune (winit + wgpu) windowing and Vulkan, also loaded at runtime.
      uiLibs = with pkgs; [
        vulkan-loader
        wayland
        libxkbcommon
        libx11
        libxcursor
        libxi
        libxrandr
        libGL
      ];
      nvidiaIcd = "/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json";

      # One shell definition; `ui` adds the harness's windowing libs and llama-server.
      mkShell = { name, ui }:
        let
          libPath = lib.strings.makeLibraryPath (cudaLibs ++ lib.optionals ui uiLibs);
          uiEnv = lib.optionalAttrs ui {
            LLAMA_SERVER_BIN = "${llamaCpp}/bin/llama-server";
          };
        in
        pkgs.mkShell {
          inherit name;
          packages = [
            pkgs.rustc
            pkgs.cargo
            pkgs.lld
            pkgs.cargo-deny
            pkgs.cargo-audit
            pkgs.git
            pkgs.pkg-config
            pkgs.libseccomp
          ] ++ cudaPackages ++ lib.optionals ui ([ llamaCpp ] ++ uiLibs);

          env = {
            CUDARC_CUDA_VERSION = "13040";
            CUBLAS_WORKSPACE_CONFIG = ":4096:8";
            TOKENIZERS_PARALLELISM = "false";
            LD_LIBRARY_PATH = "/run/opengl-driver/lib:${libPath}";
          } // uiEnv;

          shellHook = ''
            export NIX_LDFLAGS="$(printf '%s' "$NIX_LDFLAGS" | sed -E 's|-rpath [^-]*outputs/out/lib||g')"
            export LD_LIBRARY_PATH="/run/opengl-driver/lib:${libPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            export CUDARC_CUDA_VERSION="13040"
            export CUBLAS_WORKSPACE_CONFIG=":4096:8"
          '' + lib.optionalString ui ''
            if [ -f "${nvidiaIcd}" ] && [ -z "''${VK_ICD_FILENAMES:-}" ]; then
              export VK_ICD_FILENAMES="${nvidiaIcd}"
            fi
            export LLAMA_SERVER_BIN="${llamaCpp}/bin/llama-server"
          '';
        };
    in
    {
      devShells.${system} = {
        # Full workspace: CUDA engine + Rune UI + Vulkan llama-server experts.
        default = mkShell { name = "quiddity-cuda135-ui"; ui = true; };
        # CUDA engine only (servers / CI): `nix develop .#headless`.
        headless = mkShell { name = "quiddity-cuda135-headless"; ui = false; };
      };

      checks.${system} = {
        deny-config = pkgs.runCommand "quiddity-deny-config-check" { } ''
          test -f ${./deny.toml}
          test -f ${./Cargo.toml}
          test -f ${./Cargo.lock}
          touch $out
        '';
      };
    };
}
