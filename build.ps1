# build.ps1
# Utilisation: .\build.ps1 [-Push] pour automatiquement pousser vers cyberbobjr/lightrag
param(
    [switch]$Push
)

$ErrorActionPreference = "Stop"

$initPath = "lightrag/__init__.py"
if (!(Test-Path $initPath)) {
  Write-Error "Fichier introuvable: $initPath"
}

# Récupère __version__ = "x.y.z"
$content = Get-Content $initPath -Raw
$regex = '__version__\s*=\s*["\''](.*?)["\'']'
if ($content -match $regex) {
    $version = $matches[1]
} else {
    Write-Error "Impossible de trouver __version__ dans $initPath"
}

if ([string]::IsNullOrWhiteSpace($version)) { Write-Error "Version vide" }

# Nom d'image local (modifiable)
$imageName = "lightrag"
$tagged = "${imageName}:${version}"

Write-Host ">> Version détectée: $version"
Write-Host ">> Construction de l'image: $tagged"

podman build `
  --file Dockerfile `
  --tag $tagged `
  --build-arg LIGHTRAG_VERSION=$version `
  .

# Tag optionnel 'latest'
podman tag $tagged "${imageName}:latest"

# Optionnel: préparer un .env pour compose
"LIGHTRAG_VERSION=$version" | Set-Content -Encoding ascii .env

Write-Host "OK. Images locales:"
podman images --format "table {{.Repository}}\t{{.Tag}}\t{{.Created}}"

Write-Host ""

# Push automatique si demandé
if ($Push) {
    Write-Host ">> Push vers cyberbobjr/lightrag..."
    
    # Tag pour le registry cyberbobjr
    $remoteVersionTag = "cyberbobjr/lightrag:$version"
    $remoteLatestTag = "cyberbobjr/lightrag:latest"
    
    podman tag $tagged $remoteVersionTag
    podman tag $tagged $remoteLatestTag
    
    # Push des images
    Write-Host "   Pushing $remoteVersionTag..."
    podman push $remoteVersionTag
    
    Write-Host "   Pushing $remoteLatestTag..."
    podman push $remoteLatestTag
    
    Write-Host ('✓ Images poussées vers cyberbobjr/lightrag:' + $version + ' et cyberbobjr/lightrag:latest')
} else {
    Write-Host '>> Pour pousser vers cyberbobjr/lightrag, exécutez:'
    $tagCmd1 = '   podman tag ' + $tagged + ' cyberbobjr/lightrag:' + $version
    $tagCmd2 = '   podman tag ' + $tagged + ' cyberbobjr/lightrag:latest'
    $pushCmd1 = '   podman push cyberbobjr/lightrag:' + $version
    $pushCmd2 = '   podman push cyberbobjr/lightrag:latest'
    
    Write-Host $tagCmd1
    Write-Host $tagCmd2
    Write-Host $pushCmd1
    Write-Host $pushCmd2
    Write-Host ''
    Write-Host '   Ou utilisez: .\build.ps1 -Push'
}