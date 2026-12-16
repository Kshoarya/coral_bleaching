# reports/

| Folder | Contents |
| --- | --- |
| `final_report/` | `final_report.pdf` (for presenting), `figures/`, and `make_report.py`, which rebuilds every figure and table from the saved results |
| `xai/` | Output of `xai/explain.py` for the final model (`mbv3_cbam_multi_raw_noaa_s42`) and the enhanced-image model (`..._wbclahe_...`): heatmap grids, sanity check, faithfulness, brightness shortcut |
| `figures/` | Team folder for extra charts |

The HTML template and page used to build the PDF are kept locally, not on GitHub, so `make_report.py` only runs where
`final_report/report_template.html` exists. To make the PDF: open the local `final_report/final_report.html` in a browser →
Print → Save as PDF (no headers / footers).
