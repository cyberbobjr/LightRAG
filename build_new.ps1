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
    podman tag $tagged "cyberbobjr/lightrag:$version"
    podman tag $tagged "cyberbobjr/lightrag:latest"
    
    # Push des images
    Write-Host "   Pushing cyberbobjr/lightrag:$version..."
    podman push "cyberbobjr/lightrag:$version"
    
    Write-Host "   Pushing cyberbobjr/lightrag:latest..."
    podman push "cyberbobjr/lightrag:latest"
    
    Write-Host "✓ Images poussées vers cyberbobjr/lightrag:$version et cyberbobjr/lightrag:latest"
} else {
    Write-Host ">> Pour pousser vers cyberbobjr/lightrag, exécutez:"
    Write-Host "   podman tag $tagged cyberbobjr/lightrag:$version"
    Write-Host "   podman tag $tagged cyberbobjr/lightrag:latest"
    Write-Host "   podman push cyberbobjr/lightrag:$version"
    Write-Host "   podman push cyberbobjr/lightrag:latest"
    Write-Host ""
    Write-Host '   Ou utilisez: .\build.ps1 -Push'
}