# Serve the local model on http://127.0.0.1:8090 (this machine only). Free, no account.
#   powershell -ExecutionPolicy Bypass -File scripts\local_llm.ps1
# Needs about 3.1 GB of disk on first run. Files go to .cache and are checked by SHA-256.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$root = Join-Path (Split-Path $PSScriptRoot) ".cache\llama"
$bin = Join-Path $root "bin"
$model = Join-Path $root "models\Qwen3.5-4B-Q4_K_M.gguf"
New-Item -ItemType Directory -Force -Path $bin, (Split-Path $model) | Out-Null

function Get-Checked($url, $path, $sha) {
    if (-not (Test-Path $path)) { Invoke-WebRequest $url -OutFile $path -UseBasicParsing }
    if ((Get-FileHash $path -Algorithm SHA256).Hash -ne $sha) { throw "Checksum mismatch: $path" }
}

$zip = Join-Path $root "vulkan.zip"
Get-Checked "https://github.com/ggml-org/llama.cpp/releases/download/b12774/llama-b12774-bin-win-vulkan-x64.zip" $zip "d29a16265d26ef7598209caaf1a544cbfa6abe2858c24b0ce4ae6bff87a76f22"
if (-not (Test-Path "$bin\llama-server.exe")) { Expand-Archive $zip $bin -Force }
Get-Checked "https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/8d43d974efc48399cb58957ad49c8b26bf5a109c/Qwen3.5-4B-Q4_K_M.gguf" $model "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14"

& "$bin\llama-server.exe" -m $model --host 127.0.0.1 --port 8090 -c 8192 -np 1 -ngl 99 --no-webui
