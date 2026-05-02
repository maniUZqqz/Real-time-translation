@echo off
chcp 65001 >nul 2>&1
echo ============================================
echo   Real-Time Translator - Installer
echo   مترجم لحظه‌ای - نصب کننده
echo ============================================
echo.

REM Check if VPN/proxy is needed
echo Checking internet connection...
ping -n 1 pypi.org >nul 2>&1
if %errorlevel%==0 (
    echo Direct connection available.
    set PROXY_ARG=
    goto :install
)

echo Direct connection failed. Trying with proxy...
echo.

REM Try SOCKS5 proxy on localhost (V2Ray default)
set PROXY_ARG=--proxy socks5h://127.0.0.1:10808

REM Try common proxy ports
for %%P in (10808 10809 1080 7890) do (
    echo Testing 127.0.0.1:%%P ...
    pip install --proxy socks5h://127.0.0.1:%%P --timeout 10 pip >nul 2>&1
    if !errorlevel!==0 (
        set PROXY_ARG=--proxy socks5h://127.0.0.1:%%P
        echo Found working proxy on port %%P
        goto :install
    )
)

REM Try Iranian mirrors
echo Trying Iranian mirrors...
set PROXY_ARG=-i https://mirror-pypi.runflare.com/simple/ --trusted-host mirror-pypi.runflare.com

:install
echo.
echo Installing packages...
echo.

pip install %PROXY_ARG% faster-whisper>=1.0.0
pip install %PROXY_ARG% deep-translator>=1.11.4
pip install %PROXY_ARG% edge-tts>=6.1.0
pip install %PROXY_ARG% sounddevice>=0.4.6
pip install %PROXY_ARG% numpy>=1.24.0
pip install %PROXY_ARG% customtkinter>=5.2.0
pip install %PROXY_ARG% pydub>=0.25.1
pip install %PROXY_ARG% webrtcvad-wheels>=2.0.11
pip install %PROXY_ARG% scipy>=1.10.0
pip install %PROXY_ARG% simpleaudio>=1.0.4

echo.
echo ============================================
if %errorlevel%==0 (
    echo   Installation complete!
    echo   نصب کامل شد
    echo.
    echo   Run: python main.py
) else (
    echo   Some packages failed to install.
    echo   Make sure your VPN is ON and try again.
    echo   مطمئن شوید VPN روشن است
)
echo ============================================
pause
