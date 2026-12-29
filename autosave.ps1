while ($true) {
    Start-Sleep -Seconds 60
    if (git status --porcelain) {
        git add -A
        git commit -m "Auto save $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
    }
    git push --quiet
}
