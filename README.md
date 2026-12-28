# Bike-share demand forecast

A next-day forecasting prototype for Capital Bikeshare daily rentals in Washington, DC. It compares ridge regression with a same-day-last-week baseline and provides a local historical replay.

## Reproduce

Requires Python 3.10+ and NumPy. From this folder:

Run python -m unittest -v to test, then python forecast.py to regenerate metrics.json, predictions.csv and demo.html.

Open demo.html in a browser for the replay. Run python forecast.py --date 2012-08-01 to print a held-out day. If bikes.zip is absent, the script downloads and verifies the UCI archive.

For a custom estimate, supply --date and --history with 28 nonnegative daily totals, oldest to newest, ending the preceding day. Add --holiday if appropriate. The fitted model remains based on data through June 2012.

## Evaluation

After a 28-day warm-up, training ends March 2012. April-June selects alpha by MAE from 1, 10, 100 and 500. The model is refitted through June and tested on July-December 2012. Standardization is fitted within each training fit.

Each test prediction uses observed counts through the preceding day, including earlier test days: this is rolling one-step evaluation, not a multi-month forecast. Calendar and holiday are known in advance; target-day weather is used only for retrospective error slices.

On 184 test days, the weekly baseline achieved MAE 1,129.8 and RMSE 1,648.4; ridge (alpha 10) achieved MAE 816.6 and RMSE 1,121.0. Units are rentals per day. See metrics.json for bias, validation scores and slices.

## Data and limitations

Data: Fanaee-T and Gama, Bike Sharing Dataset, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset. This project uses 2011-2012 daily totals. Consult the source for attribution and reuse terms.

This is a historical single-city demonstration, not an operational forecast. It has no live feed, uncertainty intervals, station-level predictions or forecast weather. The old fixed model can drift; evaluate on newer data and retrain before real-world use.
