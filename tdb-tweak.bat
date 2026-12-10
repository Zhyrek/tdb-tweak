@echo off
rem Double-click to start tdb-tweak (the first run installs it).
cd /d "%~dp0"
rem Files written from Cygwin (e.g. a git pull in a Cygwin shell) carry Unix-style permissions that can keep
rem Windows programs out: give the program's own files the normal permissions of this folder again.
icacls . /reset /C /Q >nul 2>nul
for %%P in (launch.py pyproject.toml tdb_tweak examples tests) do if exist "%%P" icacls "%%P" /reset /T /C /Q >nul 2>nul
where py >nul 2>nul && (py -3 launch.py %*) || (python launch.py %*)
if errorlevel 1 pause
