@echo off
REM Runs the MobileNetV3 experiments for seeds 7 and 2026 (seed 42 is already done),
REM saves each run's full terminal output to logs\, then builds the mean ± std tables.
REM Start it from Anaconda Prompt, inside the coral-bleaching folder, with your environment active:
REM     training\MobileNet\run_seeds.bat

if not exist logs mkdir logs

for %%s in (7 2026) do (
    echo === seed %%s: MobileNetV3 + CBAM, NOAA to esahit ===
    python training/MobileNet/train.py --train noaa --cross esahit --seed %%s > logs\mbv3_cbam_raw_noaa_s%%s.txt 2>&1

    echo === seed %%s: MobileNetV3 no attention, NOAA to esahit ===
    python training/MobileNet/train.py --train noaa --cross esahit --attention none --seed %%s > logs\mbv3_none_raw_noaa_s%%s.txt 2>&1

    echo === seed %%s: MobileNetV3 + CBAM, esahit to NOAA ===
    python training/MobileNet/train.py --train esahit --cross noaa --seed %%s > logs\mbv3_cbam_raw_esahit_s%%s.txt 2>&1
)

echo === building summary tables ===
python training/MobileNet/summarize_seeds.py
echo === all done ===
