# Installazione (e riparazione) di Green Frame Replacer su Windows.
#
# Si avvia con un doppio clic su "Installa Green Frame.bat", nella cartella del
# programma. Fa tutto da solo e si può rilanciare quando si vuole (rifà solo
# ciò che manca):
#
#   1. scarica "uv" (strumento open source che installa Python e i pacchetti)
#      nella cartella "installazione\uv";
#   2. prepara Python 3.12, con tkinter per la finestra, nell'ambiente ".venv";
#   3. installa PyTorch per la scheda video NVIDIA, scegliendo la versione
#      adatta al driver (senza scheda NVIDIA: la versione per la CPU);
#   4. installa le altre librerie (requirements.txt, FFmpeg compreso);
#   5. se manca, prova ad aggiungere FFmpeg completo con winget (facoltativo);
#   6. crea l'icona "Green Frame Replacer" sul desktop e apre il programma.
#
# Tutto resta dentro la cartella del programma (anche Python e la cache dei
# download): per disinstallare basta cancellare la cartella e l'icona.
#
# Scritto per Windows PowerShell 5.1 (quello incluso in Windows 10 e 11).

param(
    [switch]$SoloCPU,            # PyTorch senza scheda video (prove, PC senza NVIDIA)
    [switch]$SenzaCollegamento,  # niente icona sul desktop
    [switch]$SenzaAvvio,         # non aprire il programma alla fine
    [switch]$SenzaPausa          # non aspettare Invio alla fine (uso da altri script)
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"     # i download sono molto più veloci senza barra
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# Percorsi: questo script sta in "<programma>\installazione".
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$UvVersion = "0.11.32"
$UvDir = Join-Path $PSScriptRoot "uv"
$Uv = Join-Path $UvDir "uv.exe"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot "python"   # Python dentro la cartella
$env:UV_CACHE_DIR = Join-Path $PSScriptRoot "cache"             # download dentro la cartella
$Venv = Join-Path $Root ".venv"
$Py = Join-Path $Venv "Scripts\python.exe"
$PyW = Join-Path $Venv "Scripts\pythonw.exe"


function Passo([string]$testo) {
    Write-Host ""
    Write-Host "==> $testo" -ForegroundColor Cyan
}

function Avviso([string]$testo) {
    Write-Host "    $testo" -ForegroundColor Yellow
}

function Fine([int]$codice) {
    if (-not $SenzaPausa) {
        Write-Host ""
        Read-Host "Premi Invio per chiudere questa finestra" | Out-Null
    }
    exit $codice
}

function Esegui-Python([string]$codice) {
    # Esegue un comando Python e ne ritorna l'output (stringa vuota se fallisce),
    # senza mostrare all'utente gli errori attesi (per esempio "torch non c'è").
    $vecchio = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = & $Py -c $codice 2>$null | Out-String
        if ($LASTEXITCODE -ne 0) { $out = "" }
    } catch {
        $out = ""
    } finally {
        $ErrorActionPreference = $vecchio
    }
    if ($out -eq $null) { return "" }
    return $out.Trim()
}

function Versione-CudaDriver {
    # "CUDA Version: 13.0" nell'output di nvidia-smi -> 1300 (null se non c'è NVIDIA).
    $cmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $cmd) { return $null }
    $vecchio = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = & $cmd.Source 2>$null | Out-String
    } catch {
        $out = ""
    } finally {
        $ErrorActionPreference = $vecchio
    }
    if ($out -match "CUDA Version:\s*(\d+)\.(\d+)") {
        return [int]$Matches[1] * 100 + [int]$Matches[2]
    }
    return $null
}

function Indici-PyTorch($cuda) {
    # Versioni di PyTorch da provare, dalla più adatta alla più compatibile.
    # Il driver NVIDIA dichiara la versione massima di CUDA che supporta.
    $lista = @()
    if ($cuda -ne $null) {
        if ($cuda -ge 1302) { $lista += "cu132" }
        if ($cuda -ge 1300) { $lista += "cu130" }
        if ($cuda -ge 1206) { $lista += "cu126" }
    }
    $lista += "cpu"
    return $lista
}


try {
    Write-Host "Installazione di Green Frame Replacer in: $Root" -ForegroundColor Green

    # -------------------------------------------------------------------------
    Passo "1/6  Strumento di installazione (uv $UvVersion)"
    if (-not (Test-Path $Uv)) {
        New-Item -ItemType Directory -Force -Path $UvDir | Out-Null
        $zip = Join-Path $env:TEMP "uv-$UvVersion-windows.zip"
        $url = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
        Write-Host "    Scarico $url"
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
        Expand-Archive -Path $zip -DestinationPath $UvDir -Force
        Remove-Item $zip -Force
    }
    & $Uv --version
    if ($LASTEXITCODE -ne 0) { throw "Lo strumento uv non funziona." }

    # -------------------------------------------------------------------------
    Passo "2/6  Python con la finestra del programma (tkinter)"
    if (-not (Test-Path $Py)) {
        Write-Host "    Preparo Python 3.12 (la prima volta lo scarica, circa 30 MB)..."
        # --managed-python: sempre il Python completo di uv (con tkinter), mai un
        # Python già presente nel PC che potrebbe non avere la parte grafica.
        & $Uv venv $Venv --python 3.12 --managed-python
        if ($LASTEXITCODE -ne 0) { throw "Creazione dell'ambiente Python non riuscita." }
    }
    $pyInfo = Esegui-Python "import sys, tkinter; print('Python', sys.version.split()[0], '- finestra Tk', tkinter.TkVersion)"
    if (-not $pyInfo) {
        throw "Questo Python non ha tkinter (serve per la finestra). Cancella la cartella .venv e rilancia l'installazione."
    }
    Write-Host "    $pyInfo"

    # -------------------------------------------------------------------------
    Passo "3/6  PyTorch (calcolo sulla scheda video)"
    $cuda = $null
    if (-not $SoloCPU) { $cuda = Versione-CudaDriver }
    if ($cuda -ne $null) {
        Write-Host ("    Scheda NVIDIA trovata: il driver supporta CUDA {0}.{1}" -f [math]::Floor($cuda / 100), ($cuda % 100))
    } elseif (-not $SoloCPU) {
        Avviso "Nessuna scheda NVIDIA trovata (o driver mancante): installo la versione per la CPU, più lenta."
    }
    $indici = @(Indici-PyTorch $cuda)        # @(): resta una lista anche con un solo elemento
    $torchInfo = Esegui-Python "import torch; print(torch.__version__, torch.cuda.is_available())"
    $torchOk = $false
    if ($torchInfo) {
        $gpu = $torchInfo.EndsWith("True")
        if ($gpu -or $indici[0] -eq "cpu") {
            Write-Host "    PyTorch già installato: $torchInfo"
            $torchOk = $true
        }
    }
    if (-not $torchOk) {
        Write-Host "    Download di PyTorch: con la scheda video sono circa 3 GB, può volerci un po'."
        foreach ($idx in $indici) {
            Write-Host "    Provo PyTorch per '$idx'..."
            & $Uv pip install --python $Py torch --index-url "https://download.pytorch.org/whl/$idx" --reinstall-package torch
            if ($LASTEXITCODE -ne 0) {
                Avviso "Installazione per '$idx' non riuscita, provo la successiva."
                continue
            }
            $torchInfo = Esegui-Python "import torch; print(torch.__version__, torch.cuda.is_available())"
            if ($idx -eq "cpu" -or $torchInfo.EndsWith("True")) {
                Write-Host "    PyTorch installato: $torchInfo"
                $torchOk = $true
                break
            }
            Avviso "PyTorch '$idx' non vede la scheda video, provo la versione successiva."
        }
        if (-not $torchOk) { throw "Installazione di PyTorch non riuscita (controlla la connessione a internet)." }
    }

    # -------------------------------------------------------------------------
    Passo "4/6  Altre librerie (OpenCV, NumPy, FFmpeg, ...)"
    & $Uv pip install --python $Py -r (Join-Path $Root "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "Installazione delle librerie non riuscita." }
    $check = Esegui-Python "import greenframe, cv2, numpy, scipy, PIL, imageio_ffmpeg; print('Green Frame Replacer', greenframe.__version__)"
    if (-not $check) { throw "Le librerie sono installate ma il programma non si avvia: rilancia l'installazione." }
    Write-Host "    $check: librerie a posto."

    # -------------------------------------------------------------------------
    Passo "5/6  FFmpeg"
    if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
        Write-Host "    FFmpeg già presente."
    } else {
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        $fatto = $false
        if ($winget) {
            Write-Host "    Provo ad aggiungere FFmpeg completo con winget (serve per i video HDR)..."
            $vecchio = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                & $winget.Source install --id Gyan.FFmpeg -e --silent --accept-package-agreements --accept-source-agreements
                $fatto = ($LASTEXITCODE -eq 0)
            } catch {
                $fatto = $false
            } finally {
                $ErrorActionPreference = $vecchio
            }
        }
        if ($fatto) {
            Write-Host "    FFmpeg installato."
        } else {
            Write-Host "    Uso l'FFmpeg incluso nelle librerie: va bene per i video normali (non HDR)."
        }
    }

    # -------------------------------------------------------------------------
    Passo "6/6  Icona sul desktop"
    if ($SenzaCollegamento) {
        Write-Host "    Saltato."
    } else {
        $desktop = [Environment]::GetFolderPath("Desktop")
        $shell = New-Object -ComObject WScript.Shell
        $lnk = $shell.CreateShortcut((Join-Path $desktop "Green Frame Replacer.lnk"))
        $lnk.TargetPath = Join-Path $Root "Green Frame.bat"
        $lnk.WorkingDirectory = $Root
        $ico = Join-Path $Root "greenframe\assets\icona.ico"
        if (Test-Path $ico) { $lnk.IconLocation = "$ico,0" }
        $lnk.WindowStyle = 7                     # la finestrella del .bat resta ridotta a icona
        $lnk.Description = "Green Frame Replacer"
        $lnk.Save()
        Write-Host "    Creata l'icona 'Green Frame Replacer' sul desktop."
    }

    Write-Host ""
    Write-Host "Installazione completata." -ForegroundColor Green
    if (-not $SenzaAvvio) {
        Write-Host "Apro Green Frame Replacer..."
        Start-Process -FilePath $PyW -ArgumentList "-m", "greenframe.gui" -WorkingDirectory $Root
    }
    Fine 0
} catch {
    Write-Host ""
    Write-Host "ERRORE: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Nessun file personale è stato toccato. Puoi rilanciare l'installazione quando vuoi."
    Fine 1
}
