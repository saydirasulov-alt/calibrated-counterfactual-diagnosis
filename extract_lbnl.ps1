<#
Extracts only the 15 LBNL FCU scenario files that src/lbnl_experiment.py reads,
out of the full 50-file archive. Skips files already present.

Usage (from the repository root):

    .\extract_lbnl.ps1 -Zip "C:\path\to\LBNL_FDD_Data_Sets_FCU.zip"

The archive is ~530 MB compressed; the 15 extracted files total ~1.3 GB.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Zip,

    [string]$OutDir = "data\lbnl"
)

$needed = @(
    'FCU_FaultFree',
    'FCU_SensorBias_RMTemp_+2C',
    'FCU_SensorBias_RMTemp_-2C',
    'FCU_SensorBias_RMTemp_+4C',
    'FCU_SensorBias_RMTemp_-4C',
    'FCU_VLVStuck_Cooling_0',
    'FCU_VLVStuck_Cooling_100',
    'FCU_VLVLeak_Cooling_50',
    'FCU_VLVLeak_Heating_50',
    'FCU_OADMPRStuck_0',
    'FCU_OADMPRStuck_100',
    'FCU_Fouling_Cooling_Waterside_Severe',
    'FCU_Fouling_Heating_Waterside_Severe',
    'FCU_FilterRestriction_50%',
    'FCU_FanOutletBlockage'
)

if (-not (Test-Path $Zip)) { throw "Archive not found: $Zip" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutFull = (Resolve-Path $OutDir).Path

Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [System.IO.Compression.ZipFile]::OpenRead((Resolve-Path $Zip).Path)

try {
    $done = 0
    foreach ($name in $needed) {
        $target = Join-Path $OutFull "$name.csv"

        if (Test-Path $target) {
            Write-Host ("[skip] {0}.csv already present" -f $name)
            $done++
            continue
        }

        # match on the entry's file name, ignoring the folder prefix inside the zip
        $entry = $archive.Entries | Where-Object { $_.Name -eq "$name.csv" } | Select-Object -First 1
        if (-not $entry) {
            Write-Warning ("not found in archive: {0}.csv" -f $name)
            continue
        }

        Write-Host ("[{0,2}/15] extracting {1}.csv ({2:N0} MB) ..." -f ($done + 1), $name, ($entry.Length / 1MB))
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $true)
        $done++
    }
}
finally {
    $archive.Dispose()
}

$present = (Get-ChildItem -Path $OutFull -Filter *.csv).Count
$size = (Get-ChildItem -Path $OutFull -Filter *.csv | Measure-Object -Property Length -Sum).Sum / 1GB
Write-Host ""
Write-Host ("{0}/15 files in {1}  ({2:N2} GB)" -f $present, $OutFull, $size)
if ($present -eq 15) {
    Write-Host "Ready. Now run:  python src\lbnl_experiment.py"
} else {
    Write-Host "Some files are still missing - re-run this script."
}
