@echo off
REM Runs the automatic steps. Steps 5-6 (blind labeling) need humans - see README_RUN.md
call .venv\Scripts\activate
python 00_build_master_table.py || goto :err
python 01_audit.py || goto :err
python 02_extract_features.py || goto :err
python 03_cv_experiments.py || goto :err
python 04_analysis.py || goto :err
python 07_error_gallery.py || goto :err
echo.
echo ALL DONE - results are in research_results\final_pipeline
pause
goto :eof
:err
echo.
echo A STEP FAILED - read the message above (re-running continues where it stopped)
pause
