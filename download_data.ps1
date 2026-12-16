# 将 Fashion-MNIST 和 MNIST 原始数据放到 torchvision 的目录结构里。
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$fashion_base = "data/FashionMNIST/raw"
$mnist_base = "data/MNIST/raw"
New-Item -ItemType Directory -Force -Path $fashion_base, $mnist_base | Out-Null

# Fashion-MNIST 这一组每次重下。
Remove-Item "$fashion_base\*.gz" -Force -ErrorAction SilentlyContinue
Remove-Item "$fashion_base\*.ubyte" -Force -ErrorAction SilentlyContinue

$fashion_files = @(
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz"
)
$mnist_files = $fashion_files

$fashion_url = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
$mnist_url = "https://ossci-datasets.s3.amazonaws.com/mnist/"

foreach ($f in $fashion_files) {
    $dst = Join-Path $fashion_base $f
    if (-not (Test-Path $dst)) {
        Write-Host "downloading fashion/$f"
        Invoke-WebRequest -Uri ($fashion_url + $f) -OutFile $dst
    }
}
foreach ($f in $mnist_files) {
    $dst = Join-Path $mnist_base $f
    if (-not (Test-Path $dst)) {
        Write-Host "downloading mnist/$f"
        Invoke-WebRequest -Uri ($mnist_url + $f) -OutFile $dst
    }
}
Write-Host "done. sizes:"
Get-ChildItem $fashion_base, $mnist_base | Select-Object Name, Length
