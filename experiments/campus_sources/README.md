# Do local emission sources improve campus PM2.5 predictions?

Historical intersection traffic counts gave a small outdoor improvement on both development checks. Restaurant proximity and proximity to the St. George Street food-truck corridor increased outdoor error. Keep the existing competition scorer. The seven previously inspected later dates were excluded from this experiment.

![Outdoor sampling, food-premises locations, intersections and the St. George Street corridor](campus.png)

| Outdoor mean daily RMSE (µg/m³) | One date held out | Three-date blocks |
| --- | ---: | ---: |
| Original | 3.509 | 3.439 |
| Traffic | 3.490 | 3.407 |
| Restaurants | 3.516 | 3.442 |
| Truck corridor | 3.534 | 3.474 |
| All three | 3.563 | 3.499 |

We retained the original spatial ridge model and its station fallback. Each comparison added outdoor predictors with the same ridge penalty. Indoor predictions came from the original model. Each of the 19 development dates with labelled cells counted equally. Across both settings, the traffic model scored 3.237 versus 3.232 when a single date was held out and 3.162 versus 3.180 on the three-date blocks. [Daily results](daily.csv)

The broader campus window contained 427 unique coordinates for likely restaurant kitchens identified by establishment name and 268 intersections with historical traffic counts. Source records precede the first sampling day. Counts describe typical morning and afternoon traffic and heavy vehicles. Restaurant features use distance, concentration within the neighbourhood, meal periods and whether the measured wind came from nearby kitchens. The airport provides the previous hour’s wind. U of T identifies St. George Street near Bahen, Sidney Smith and Robarts as a common vending corridor. We used proximity to that corridor and weekday lunch hours. These proxies do not establish that cooking, truck operation or a particular traffic volume occurred during a walk. [DineSafe](https://open.toronto.ca/dataset/dinesafe/) · [Turning movement counts](https://open.toronto.ca/dataset/traffic-volumes-at-intersections-for-all-modes/) · [Campus food-truck locations](https://www.studentlife.utoronto.ca/service/askme-anything-faqs/)

To reproduce from the repo root in VS Code, run `python src/prepare.py` and `python experiments/campus_sources/study.py`. The clipped source snapshots are included.
