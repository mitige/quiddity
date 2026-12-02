{
  description = "haec-harness — Minimalistic DeepSeek-style full-Rust Rune UI harness for quiddity / marrow v2";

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
      llamaCpp = pkgs.llama-cpp.override { vulkanSupport = true; };
      cudaLibs = [
        cuda.cuda_nvrtc.lib
        cuda.libcublas.lib
        cuda.cudnn.lib
        cuda.cuda_cudart
        cuda.libcurand.lib
      ];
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
      allLibPath = pkgs.lib.strings.makeLibraryPath (cudaLibs ++ uiLibs);
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        name = "haec-harness-rune-cuda135";
        packages = [
          pkgs.rustc
          pkgs.cargo
          pkgs.lld
          pkgs.git
          pkgs.pkg-config
          pkgs.libseccomp
          llamaCpp
        ] ++ [
          cuda.cuda_nvrtc
          cuda.cuda_cudart
          cuda.cuda_crt
          cuda.libcublas
          cuda.cudnn
          cuda.cccl
          cuda.nvtx
        ] ++ uiLibs;

        env = {
          CUDARC_CUDA_VERSION = "13040";
          CUBLAS_WORKSPACE_CONFIG = ":4096:8";
          TOKENIZERS_PARALLELISM = "false";
          VK_ICD_FILENAMES = "/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json";
          LLAMA_SERVER_BIN = "${llamaCpp}/bin/llama-server";
          LD_LIBRARY_PATH = "/run/opengl-driver/lib:${allLibPath}";
        };

        shellHook = ''
          export NIX_LDFLAGS="$(printf '%s' "$NIX_LDFLAGS" | sed -E 's|-rpath .*outputs/out/lib||')"
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${allLibPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export CUDARC_CUDA_VERSION="13040"
          export CUBLAS_WORKSPACE_CONFIG=":4096:8"
          export VK_ICD_FILENAMES="/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json"
          export LLAMA_SERVER_BIN="${llamaCpp}/bin/llama-server"
        '';
      };
    };
}
