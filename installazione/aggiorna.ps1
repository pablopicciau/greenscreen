# Aggiornamento di Green Frame Replacer su Windows.
#
# Si avvia con un doppio clic su "Aggiorna Green Frame.bat". Scarica l'ultima
# versione del programma da GitHub (il progetto è pubblico: non serve nessun
# account), aggiorna le librerie se serve e riapre il programma.
#
# * Cartella installata dal pacchetto (senza git): scarica l'archivio ZIP
#   dell'ultima versione e copia i file nuovi sopra quelli vecchi. L'ambiente
#   Python (.venv), Python stesso e i download restano dove sono.
# * Cartella di sviluppo con git: "git fetch" + avanzamento veloce. Se ci sono
#   modifiche locali che git non sa unire da solo, si ferma senza toccare nulla.
#
# Scritto per Windows PowerShell 5.1 (quello incluso in Windows 10 e 11).

param(
    [switch]$SenzaPausa          # non aspettare Invio alla fine (uso da altri script)
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Repo = "pablopicciau/greenscreen"
$Branch = "claude/happy-mccarthy-3q45bv"
$PyW = Join-Path $Root ".venv\Scripts\pythonw.exe"


function Fine([int]$codice) {
    if (-not $SenzaPausa) {
        Write-Host ""
        Read-Host "Premi Invio per chiudere questa finestra" | Out-Null
    }
    exit $codice
}

function Programma-Aperto {
    # True se Green Frame Replacer di questa cartella è aperto (i file in uso non si aggiornano bene).
    $venv = Join-Path $Root ".venv"
    $proc = Get-Process -Name pythonw, python -ErrorAction SilentlyContinue | Where-Object {
        try { $_.Path -and $_.Path.StartsWith($venv, [StringComparison]::OrdinalIgnoreCase) } catch { $false }
    }
    return [bool]$proc
}


try {
    Write-Host "Aggiornamento di Green Frame Replacer in: $Root" -ForegroundColor Green
    while (Programma-Aperto) {
        Write-Host ""
        Write-Host "Green Frame Replacer è aperto: chiudilo (salva prima le correzioni) e poi premi Invio." -ForegroundColor Yellow
        Read-Host | Out-Null
    }

    $git = Get-Command git -ErrorAction SilentlyContinue
    if ((Test-Path (Join-Path $Root ".git")) -and $git) {
        # ---------------------------------------------------------------------
        Write-Host ""
        Write-Host "==> Scarico l'ultima versione con git" -ForegroundColor Cyan
        & $git.Source fetch origin $Branch
        if ($LASTEXITCODE -ne 0) { throw "Download con git non riuscito: controlla la connessione a internet." }
        & $git.Source merge --ff-only FETCH_HEAD
        if ($LASTEXITCODE -ne 0) {
            throw ("Questa cartella ha modifiche locali che git non può unire da solo: non ho cambiato nulla. " +
                   "Aggiorna con la tua chat locale di Claude, oppure scarica il pacchetto nuovo dalla pagina di download.")
        }
    } else {
        # ---------------------------------------------------------------------
        Write-Host ""
        Write-Host "==> Scarico l'ultima versione da GitHub" -ForegroundColor Cyan
        $url = "https://github.com/$Repo/archive/refs/heads/$Branch.zip"
        $zip = Join-Path $env:TEMP "greenframe-aggiornamento.zip"
        $tmp = Join-Path $env:TEMP "greenframe-aggiornamento"
        Write-Host "    $url"
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
        if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
        Expand-Archive -Path $zip -DestinationPath $tmp -Force
        $src = Get-ChildItem -Path $tmp -Directory | Select-Object -First 1
        if (-not $src) { throw "L'archivio scaricato è vuoto." }
        # Copia i file nuovi sopra i vecchi (nessun file viene cancellato).
        & robocopy $src.FullName $Root /E /NFL /NDL /NJH /NJS /NP | Out-Null
        if ($LASTEXITCODE -ge 8) { throw "Copia dei file nuovi non riuscita (robocopy, codice $LASTEXITCODE)." }
        Remove-Item $zip -Force
        Remove-Item $tmp -Recurse -Force
    }
    Write-Host "    Programma aggiornato." -ForegroundColor Green

    # -------------------------------------------------------------------------
    # Librerie: lo script di installazione (appena aggiornato anche lui) rifà
    # solo ciò che manca, poi riapre il programma.
    & (Join-Path $PSScriptRoot "installa.ps1") -SenzaPausa
    if ($LASTEXITCODE -ne 0) { throw "Aggiornamento delle librerie non riuscito (vedi sopra)." }
    Fine 0
} catch {
    Write-Host ""
    Write-Host "ERRORE: $($_.Exception.Message)" -ForegroundColor Red
    Fine 1
}
