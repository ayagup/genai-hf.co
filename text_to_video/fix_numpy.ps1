# Quick Fix Script for NumPy Compatibility Issue
# Run this script to fix the NumPy version incompatibility

Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "OpenSora NumPy Compatibility Fix Script" -ForegroundColor Cyan
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host ""

# Check current NumPy version
Write-Host "Checking current NumPy version..." -ForegroundColor Yellow
try {
    $numpyVersion = python -c "import numpy; print(numpy.__version__)" 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Current NumPy version: $numpyVersion" -ForegroundColor Green
        
        if ($numpyVersion -like "2.*") {
            Write-Host "NumPy 2.x detected - needs downgrade!" -ForegroundColor Red
            $needsDowngrade = $true
        } else {
            Write-Host "NumPy 1.x detected - compatible!" -ForegroundColor Green
            $needsDowngrade = $false
        }
    } else {
        Write-Host "NumPy not installed" -ForegroundColor Red
        $needsDowngrade = $true
    }
} catch {
    Write-Host "Error checking NumPy version" -ForegroundColor Red
    $needsDowngrade = $true
}

Write-Host ""

if ($needsDowngrade) {
    Write-Host "Fixing NumPy version..." -ForegroundColor Yellow
    Write-Host ""
    
    # Uninstall current NumPy
    Write-Host "Step 1: Uninstalling current NumPy..." -ForegroundColor Cyan
    python -m pip uninstall numpy -y
    
    # Install NumPy 1.x
    Write-Host "Step 2: Installing NumPy 1.x..." -ForegroundColor Cyan
    python -m pip install "numpy<2.0.0"
    
    # Reinstall packages that depend on NumPy
    Write-Host "Step 3: Reinstalling dependent packages..." -ForegroundColor Cyan
    python -m pip install --force-reinstall --no-cache-dir scikit-learn matplotlib 2>$null
    
    Write-Host ""
    Write-Host "NumPy fix complete!" -ForegroundColor Green
} else {
    Write-Host "NumPy version is compatible. No action needed." -ForegroundColor Green
}

Write-Host ""
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "Verifying installation..." -ForegroundColor Yellow
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host ""

# Run verification
python test_installation.py

Write-Host ""
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "=" * 70 -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "1. If all tests passed, try running: python simple_inference.py" -ForegroundColor White
Write-Host "2. If issues persist, check TROUBLESHOOTING.md" -ForegroundColor White
Write-Host ""
