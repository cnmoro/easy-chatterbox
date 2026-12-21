@echo off
setlocal
cd /d "%~dp0"
if exist "easy-chatterbox.exe" (
  easy-chatterbox.exe --open
) else (
  cargo run --release --locked -- --open
)
if errorlevel 1 pause
