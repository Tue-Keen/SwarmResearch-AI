# Used by web-search.bat. Reads the key from the environment, so it never appears in a command line.
$key = "$env:TAVILY_KEY".Trim().Trim('"')
if ($key -notmatch '^tvly-[A-Za-z0-9_-]{8,}$' -or $key -match 'your-key') {
    Write-Host "That does not look like a Tavily key, so nothing was changed. It should start with tvly-"
    exit 1
}
$path = Join-Path (Get-Location) ".env"
$wanted = [ordered]@{ SEARCH_PROVIDER = "tavily"; SEARCH_API_KEY = $key }
$lines = @([System.IO.File]::ReadAllLines($path))
foreach ($name in $wanted.Keys) {
    $line = "$name=$($wanted[$name])"
    $lines = @($lines | Where-Object { $_ -notmatch "^\s*$name\s*=" }) + $line
}
# WriteAllLines writes UTF-8 without a byte order mark, which would hide the first setting.
[System.IO.File]::WriteAllLines($path, [string[]]$lines)
