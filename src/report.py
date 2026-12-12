"""Generate the standalone HTML report and its paginated PDF from the verified outputs."""
import base64
import html
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
import pandas as pd
from model import ROOT,RES,WORK,read_station

OUT=ROOT/"report"
TITLES={"mean":"Training mean","clock_setting":"Time and setting","spatial":"Time, setting and location",
        "station_context":"Station, time and setting","station_spatial":"Station, time, setting and location"}


def data(name):
    return json.loads((RES/name).read_text(encoding="utf-8"))


def esc(x):
    return html.escape(str(x),quote=True)


def table(head, rows, css=""):
    th="".join("<th>"+esc(v)+"</th>" for v in head)
    body="".join("<tr>"+"".join("<td>"+esc(v)+"</td>" for v in row)+"</tr>" for row in rows)
    return f'<table class="{css}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def fig(name,caption,height):
    url=base64.b64encode((OUT/"figures"/(name+".png")).read_bytes()).decode()
    return f'<figure><img style="max-height:{height}in" alt="{esc(caption)}" src="data:image/png;base64,{url}"><figcaption>{esc(caption)}</figcaption></figure>'


def metric(v,label):
    return f'<div class="metric"><strong>{esc(v)}</strong><span>{esc(label)}</span></div>'


def page(i,tag,title,body):
    return f'<section class="sheet"><div class="top"><span>STA465 · University of Toronto</span><span>{tag}</span></div><h{1 if i==1 else 2}>{title}</h{1 if i==1 else 2}>{body}<div class="foot"><span>Kevin Yamada &nbsp; / &nbsp; AirBeam project, Fall 2026</span><span>{i} / 8</span></div></section>'


def build():
    s=pd.read_csv(RES/"sessions.csv");a=data("data_audit.json");u=data("personal_summary.json")
    sel=data("model_selection.json");diff=data("paired_day_differences.json")
    sc=pd.read_csv(RES/"validation_summary.csv")
    evidence=pd.read_csv(RES/"route_evidence.csv")
    pc=pd.read_csv(RES/"personal_observations.csv.gz")
    checked=pc[pc.setting=="Outdoor"]
    model=sel["campus"];per=sel["personal"]
    def val(task,subset,spec,field="rmse"):
        return sc[(sc.task==task)&(sc.subset==subset)&(sc.model==spec)][field].iat[0]
    def cvtable(tasks,subset,names):
        return [[TITLES[m],*[f"{val(task,subset,m):.2f}" for task in tasks]] for m in names]
    pages=[]
    intro=f"""<p class="deck">Personal PM2.5 on nine Toronto routes and a spatial prediction model for the St. George campus.</p>
    <div class="metrics">{metric(f"{u['mean']:.2f}","Personal mean · µg/m³")}{metric(f"{u['station']:.2f}","Downtown reference · µg/m³")}{metric(f"{s['mean'].min():.2f}–{s['mean'].max():.2f}","Range of session means · µg/m³")}</div>
    <p>The average over all recorded seconds almost exactly matched the downtown monitor. Individual trips told a different story. On October 7 the midday session averaged {abs(s.gap.iloc[5]):.2f} µg/m³ below the reference and the final session averaged {s.gap.iloc[6]:.2f} above it.</p>"""
    intro+=fig("session_comparison","Figure 1. Each pair compares the AirBeam session mean with the downtown reading assigned to the same recorded seconds. Sessions are ordered by Toronto time.",1.95)
    intro+="<h3>Personal sampling sessions</h3>"
    intro+=table(["Session","October","Local start–end","Readings","Mean","Median","Peak","Station","Gap"],
      [[r.session,r.date[-2:],r.start[:5]+"–"+r.end[:5],f"{r.n:,}",f"{r.mean:.2f}",f"{r.median:.0f}",f"{r.peak:.0f}",f"{r.station:.2f}",f"{r.gap:+.2f}"] for r in s.itertuples()],"tight")
    intro+=f"""<p class="small">All concentrations and differences are in µg/m³. Gap is AirBeam minus station. Peaks are single readings. Each second receives one vote in the overall mean. Giving each session one vote changes the average gap to {u['equal_session_gap']:+.2f} µg/m³.</p>"""
    pages.append(page(1,"Personal exposure and campus prediction","Air quality along campus routes",intro))

    locations=f"""<p class="deck">The October export covers three days and {u['session_minutes']:.0f} elapsed minutes of sampling. I carried the sensor on my usual walks to class and meetings. My schedule brought me back through parts of campus at different times of day.</p>"""
    locations+=fig("nine_routes","Figure 2. Each map has the same extent, with north up. Dots are 10-second average locations and concentrations. An open circle marks the start and a cross marks the end. Colours saturate at 15 µg/m³. Grey lines are City of Toronto streets.",5.10)
    locations+="""<p class="small">The original title for S3 is “Oct6 class”. Its timestamp places it on October 7 in Toronto. S8 and S9 both name Robarts, and their GPS tracks show the same stop.</p>
    <h3>What each session contributes to the comparison</h3>
    <p><b>October 5.</b> S1 gives an early-afternoon outdoor reference. S2 extends the comparison later in the day and farther east. <b>October 7.</b> S3 captures the early class trip. S4 crosses the north side of campus. S5 and S6 cover a similar diagonal in opposite directions, allowing a morning–midday comparison. S7 extends the window to the late-afternoon return corridor.</p>
    <p><b>October 10.</b> S8 measures the trip toward Robarts. S9 starts at the earlier endpoint and travels back along a similar route. Their means differ by 0.60 µg/m³, with both trips matched to a station value of 3. These comparisons describe the recorded itinerary. Nighttime, indoor routines and time between trips fall outside the observed sample.</p>"""
    pages.append(page(2,"Aim 1 · Sampling design","Where the recordings took place",locations))

    peaks=f"""<p class="deck">October 7 had the highest daily mean, 6.13 µg/m³. The October 5 and 10 means were 2.35 and 2.82. The station also read higher on October 7.</p>"""
    peaks+=fig("nine_traces","Figure 3. Solid lines show personal one-minute means. Dashed lines show the matched downtown clock-hour concentration. Each panel uses the same time and concentration scales. Short first and last minutes use the available readings.",3.62)
    peaks+=f"""<h3>Two peaks with different evidence</h3>
    <p><b>S1, October 5 at 13:10:46.</b> The outdoor reading reached 30 µg/m³ about {evidence.peak_distance_m.iloc[0]:.0f} m from the St George Street centreline. The 61-second window centred on it averaged {evidence.around_peak_mean.iloc[0]:.2f}. The full session averaged {s['mean'].iloc[0]:.2f}. Roadside emissions or resuspended dust are plausible explanations for a brief local rise.</p>
    <p><b>S7, October 7 at 17:09:55.</b> The reading reached 46 µg/m³. The surrounding 61 seconds averaged {evidence.around_peak_mean.iloc[6]:.2f} and {int(evidence.above20.iloc[6])} individual readings exceeded 20. The peak was about {evidence.peak_distance_m.iloc[6]:.0f} m from the nearest mapped arterial, Yonge Street, in a section whose setting was unconfirmed. The trace shows a sustained short episode. No observation identifies a passing vehicle, smoke, construction, cooking or another specific source.</p>
    <p><b>Repeated routes.</b> S5 and S6 followed a similar path in opposite directions. My mean fell from 5.89 to 5.51 µg/m³ while the monitor rose from 5.00 to 7.98. That divergence is consistent with a change in the downtown background that did not reach my route at the same time. A difference in wind or in the two sensors’ responses could also explain it.</p>
    <p><b>Road proximity across sessions.</b> In {int((evidence.near_minus_far>0).sum())} of 9 sessions, mean PM2.5 was higher within 25 m of a major or minor arterial centreline than at least 75 m away. Differences ranged from {evidence.near_minus_far.min():+.2f} to {evidence.near_minus_far.max():+.2f} µg/m³. These comparisons give equal weight to occupied minute-by-50 m cells. Time of day, route choice, road width and GPS error all limit source attribution.</p>"""
    pages.append(page(3,"Aim 1 · Variation and possible sources","What changed along the way",peaks))

    perbody=f"""<h3>Personal exposure and the downtown monitor</h3>
    <p>Ontario station 31130 measures outdoor air at 55 John Street. I carried the AirBeam on each trip. Each of the {len(pc):,} readings was paired with the station’s posted Toronto clock hour. There were {u['hours']} distinct station hours. PM2.5 was higher than the reference for {u['above_station_pct']:.1f}% of readings and equal for {u['equal_station_pct']:.1f}%.</p>
    <p>Shifting the reference one hour earlier changes the overall difference to {u['prior_gap']:+.2f} µg/m³. Using the next hour gives {u['next_gap']:+.2f}. The exact equality after rounding depends on the matching convention. The monitor is several kilometres from parts of the route and averages over an hour.</p>
    <h3>Where the indoor/outdoor labels came from</h3>
    <p>I was outdoors throughout my on-campus sampling. The {a['matched']:,} readings identified in the course’s campus extract therefore have an outdoor label. The remaining {len(pc)-a['matched']:,} have an unknown setting. The personal data table carries the label, its source, an indoor-setting field and a separate building-outline comparison. No personal indoor interval was documented.</p>
    <p>The confirmed outdoor subset averaged {checked.pm.mean():.2f} µg/m³, versus {checked.same_hour.mean():.2f} at the station for the same seconds. A personal indoor–outdoor contrast cannot be estimated from this export.</p>
    <h3>Can a spatial model predict another trip?</h3>
    <p>The personal model learns a smooth location effect from {a['personal_bins']} occupied minute-by-50 m cells, plus time, setting and the station’s earlier reading. Each complete session was held out in turn. A second check held out all trips on one date.</p>"""
    perbody+=table(["Model","Hold out one session","Hold out one date"],cvtable(["personal_sessions","personal_days"],"all",["mean","spatial","station_context","station_spatial"]))
    perbody+=f"""<p class="small">Mean held-group RMSE in µg/m³. Lower is better. Nine sessions and three dates contribute equally within their respective columns.</p>
    <p>The spatial model improved on the training mean for a held-out trip ({val('personal_sessions','all',per):.2f} versus {val('personal_sessions','all','mean'):.2f}). On a new date the training mean did slightly better ({val('personal_days','all','mean'):.2f} versus {val('personal_days','all',per):.2f}). Repeat visits on more days would help distinguish a local effect from the background on one particular day.</p>
    <h3>What the sensor log could not establish</h3><p>Field photos or timed notes could identify traffic stops, active construction, visible smoke or shelter. Wind, humidity, inlet position and a period beside the reference monitor would help distinguish environmental changes from sensor response. Without a timed activity log, the source of an individual peak remains uncertain.</p>"""
    pages.append(page(4,"Aim 1 · Exposure model","Predicting a personal route",perbody))

    campus=f"""<p class="deck">Across 28 sampled dates, the pooled campus data support a model for a location, time and reported indoor/outdoor setting.</p>
    <div class="metrics">{metric(f"{a['class_rows']:,}","Rows in the class release")}{metric(f"{a['campus_rows']:,}","Rows after the personal-data merge")}{metric(f"{a['campus_bins']:,}","Occupied time–location–setting cells")}</div>
    <p>For the initial campus analysis, the class release contained PM2.5, timestamps and GPS throughout. It lacked an indoor/outdoor label on {a['class_missing']['indoor']:,} rows ({100*a['class_missing']['indoor']/a['class_rows']:.1f}%). PM1 was missing on 11,686 rows. PM10, temperature and humidity were each missing on 240,193. Neither the other particle channels nor the sensor weather variables enter the models.</p>
    <p>Matches used the timestamp, coordinates rounded to six decimals and PM2.5. All {a['matched']:,} matches shared the UTC clock from Kevin’s export and received Toronto local time. Of the unmatched personal readings, {a['added']} were inside the convex hull of the class locations and joined the campus training data. The other {a['outside']:,} were used for personal analysis only. The hull approximates the sampled footprint.</p>"""
    campus+=fig("campus_maps","Figure 4. A shows raw sampling density. B and C show fitted scenarios for November 11 at noon, using the 11 a.m. station value of 13 µg/m³. Both use the same colour scale. Predictions are drawn within the sampled hull and within 150 m of an observed location. The hypothetical indoor scenario spans the same grid as the outdoor one.",2.35)
    campus+="""<h3>What the class recorded</h3>
    <p>After merging, 40,207 indoor readings averaged 2.42 µg/m³, 51,459 outdoor readings averaged 5.04, and 165,068 unlabelled readings averaged 6.39. These are sampling-weighted summaries across different routes and days. They do not isolate a causal effect of going indoors.</p>
    <p>Building outlines gave a useful check on GPS. Of 2,267 indoor-labelled analysis cells, 481 lay at least 10 m inside a footprint and 215 at least 10 m outside. The remaining 1,571 lay near an edge. Replacing missing field labels with a footprint classification would introduce errors.</p>"""
    pages.append(page(5,"Aim 2 · Campus coverage","Building the campus dataset",campus))

    trial=f"""<p class="deck">On the seven latest class sampling dates, the original spatial regression with the downtown station had a mean daily error of {val('campus_later_days','labelled',model):.2f} µg/m³, compared with {val('campus_later_days','labelled','mean'):.2f} for the training mean.</p>
    <p>The first 21 dates formed the development set. Each date was left out in turn when comparing spatial models with and without the station. Nineteen dates contained labelled target cells. The final seven dates, November 9–16, were reserved until model selection was complete. Setting-labelled locations are the primary test because the instructor supplies settings.</p>"""
    trial+=table(["Model","Development RMSE","Later-date RMSE","Later-date MAE"],
         [[TITLES[m],f"{val('campus_development','labelled',m):.2f}",f"{val('campus_later_days','labelled',m):.2f}",f"{val('campus_later_days','labelled',m,'mae'):.2f}"] for m in TITLES])
    trial+=fig("held_days","Figure 5. Each marker is one entire held-out date. The comparison covers 1,289 labelled analysis cells representing 34,562 readings. Training means and model coefficients use development dates only.",2.10)
    comp=diff["station_context"]
    trial+=f"""<h3>How much did location add?</h3>
    <p>Adding location to the station, time and setting model lowered mean daily RMSE by {abs(comp['mean']):.2f} µg/m³. It improved {comp['days_better']} of seven individual dates. A paired date bootstrap gave a 95% interval of {comp['lo']:+.2f} to {comp['hi']:+.2f} for spatial minus nonspatial error. With seven dates and possible dependence between adjacent days, this interval is descriptive.</p>
    <p>Holding out east, central and west areas with a 150 m buffer gave labelled-cell RMSE of {val('campus_areas','labelled',model):.2f}. On later dates, indoor RMSE was {val('campus_later_days','indoor',model):.2f} and outdoor RMSE was {val('campus_later_days','outdoor',model):.2f}. Predictions averaged {abs(val('campus_later_days','indoor',model,'bias')):.2f} µg/m³ below the indoor observations. Among same-hour, same-setting held-out residuals, semivariance rose from 2.25 (µg/m³)² at 0–100 m to 10.22 at 750–1,000 m. The spatial fit leaves some location structure.</p>
    <p>Classmates’ timestamps had no offset. Treating all unverified clocks as UTC instead of Toronto time raised later-date labelled RMSE to {val('campus_UTC_sensitivity','labelled',model):.2f}. The reported performance depends partly on this unresolved metadata.</p>"""
    pages.append(page(6,"Aim 2 · Held-out performance","Testing the baseline on later dates",trial))

    release = data("walk_audit.json")
    coverage = pd.read_csv(RES/"walk_coverage.csv")
    estimates = pd.read_csv(ROOT/"submission/predictions.csv")
    means = estimates.groupby("date").pm2_5_prediction.mean()
    checks = pd.read_csv(RES/"walk_validation.csv")
    errors = checks.groupby("settings").rmse.mean()
    daily = checks.pivot(index="day", columns="settings", values="rmse")
    wins = int((daily.provided < daily.hidden).sum())
    walks = f"""<p class="deck">The release contains {release['rows']:,} locations and times across ten dates. The indoor/outdoor field is pending. Each row receives a provisional estimate from the model for unknown settings.</p>
    <h3>How much do the missing labels matter?</h3>
    <p>I evaluated the same {int(checks[checks.settings.eq('provided')].readings.sum()):,} labelled class readings twice on seven October dates, once with their settings hidden and once with them provided. Each fit used earlier dates only. Mean daily RMSE fell from <b>{errors.hidden:.2f} to {errors.provided:.2f} µg/m³</b> with the labels. They improved predictions on {wins} of seven dates. These dates were used in model development, so this comparison describes sensitivity to the missing field.</p>
    <p>Page 6 evaluates the baseline on averaged cells. Here I score individual readings for the final model. The instructor measurements remain unavailable, so the table below describes predictions only.</p>
    <h3>What the model predicts for each walk date</h3>"""
    walks += table(["Date", "Rows", "Earlier dates", "Station available", "Mean prediction"],
                   [[pd.Timestamp(r.date).strftime("%b %d"), f"{r.rows:,}", r.train_dates,
                     f"{r.prior_station:,}", f"{means.loc[r.date]:.2f}"] for r in coverage.itertuples()])
    walks += f"""<p class="small">Mean prediction is the average of the row estimates in µg/m³. “Earlier dates” counts eligible class sampling days. Station availability counts rows with a PM2.5 value for the previous Toronto clock hour.</p>
    <h3>Keeping training separate from the instructor walks</h3>
    <p>The course files both include September 30. I excluded the entire date from the final fits, along with all other instructor dates and the seven reserved class dates. That leaves just two earlier days for the first walk. For the October and November walks I had 13 and 20 days respectively.</p>
    <p>I matched my records by timestamp and GPS alone, corrected their UTC times and kept my outdoor labels. Each fit counted eligible records once. Other timestamps without an offset use Toronto time.</p>
    <p>The station covered {release['station_covered']:,} rows. On November 27, three missing station hours affected {release['rows']-release['station_covered']:,} rows, which used the spatial model without a station term. The public archive lacks original publication times. The estimates use historical data and may differ from a live forecast.</p>"""
    pages.append(page(7, "Aim 2 · Instructor walks", "Predictions for the ten sampling dates", walks))

    last="""<h3>Prediction equation</h3>
    <p>Each model predicts the arithmetic mean PM2.5 in an occupied 50 m cell, local minute and setting. Longitude and latitude are converted to east and north metres around 43.664° N, 79.395° W. An occupied cell receives one vote in fitting. This limits the weight of a sensor that remains still and reports every second.</p>
    <p>The ridge regression adds an intercept, daily sine/cosine terms at one and two cycles per day, a weekend indicator, indoor and outdoor indicators, and 49 Gaussian distance weights on a fixed 300 m lattice. A point’s weight at centre <i>c</i> is exp(−distance² / (2 × 280²)). Nearby observations therefore share more location information. The station term uses the previous clock-hour label, interacts with setting, and includes an indicator for missing station data. Penalties are 15 for campus and 5 for personal fits. Predictions are truncated at zero.</p>
    <p>When the station value is unavailable, a separately fitted time, setting and location model supplies the prediction. Figure 4 illustrates the original regression refitted on all class dates. The separate walk models on page 7 use only eligible earlier dates.</p>
    <h3>Local adjustment for the instructor walks</h3>
    <p>The final regression adds a second copy of the design columns active only for missing settings. This lets unlabelled records follow a different pattern. For a known setting, I subtract the mean training residual for its hour and setting from each residual, then average by day and 50 m cell. This limits the effect of a temporary rise in PM on the estimated location effect.</p>
    <p>For each earlier day, the nearest cell with the same setting within 75 m contributes a residual with weight <i>w</i> = exp(−distance² / (2 × 50²)). The correction is Σ(<i>w</i> × residual) / (3 + Σ<i>w</i>). With no suitable neighbour or no setting, the correction is zero. I floor the estimate at zero after applying it.</p>
    <h3>Data, methods and reproducibility</h3>
    <ol>
      <li>Kevin Yamada. AirCasting PM2.5 export, October 5–10, 2026. Nine session IDs, UTC timestamps and GPS coordinates. I recorded my usual routes to class and meetings and confirmed that the campus segments were outdoors.</li>
      <li>Y. Junglee and the STA465 class. <a href="https://github.com/yovnajunglee/AirBeam-Fall2026/tree/34e94bccb4e63eb50567c7e613aaac7b532b0e11">Fall 2026 training data</a> and <a href="https://github.com/yovnajunglee/AirBeam-Fall2026/tree/e9c93a302c3824e2689cfe09589c63bcbbe64bdd/data">instructor locations and times</a>.</li>
      <li>Ontario Ministry of the Environment, Conservation and Parks. <a href="https://www.airqualityontario.com/history/station.php?stationid=31130">Toronto Downtown monitoring station, 55 John St.</a> Hourly PM2.5 tables use local clock labels. Recent data are provisional.</li>
      <li>City of Toronto Open Data. <a href="https://open.toronto.ca/dataset/toronto-centreline-tcl/">Toronto Centreline</a> and <a href="https://open.toronto.ca/dataset/topographic-mapping-building-outlines/">Topographic Mapping – Building Outlines</a>. WGS84 extracts clipped to the study neighbourhood.</li>
      <li>Roberts et al. (2017). <a href="https://doi.org/10.1111/ecog.02881">Cross-validation strategies for data with temporal and spatial structure</a>. <i>Ecography</i>, 40, 913–929. US EPA (2022). <a href="https://www.epa.gov/air-sensor-toolbox/how-use-air-sensors-air-sensor-guidebook">The Enhanced Air Sensor Guidebook</a>.</li>
    </ol>
    <p class="small">The accompanying archive includes both fitted models, the scoring code and the predictions. Concentrations throughout are PM2.5 in micrograms per cubic metre.</p>"""
    pages.append(page(8,"Methods and sources","Model specification and data sources",last))
    style=(ROOT/"src/report.css").read_text(encoding="utf-8-sig")
    dest=OUT/"AirBeam_Report.html"
    dest.write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Air quality along campus routes — Kevin Yamada</title><style>'+style+'</style></head><body>'+"\n".join(pages)+"</body></html>",encoding="utf-8")
    return dest


def pdf(doc):
    candidates=[os.environ.get("CHROME_BIN"),shutil.which("chromium"),shutil.which("google-chrome"),
           r"C:\Program Files\Google\Chrome\Application\chrome.exe",r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
           "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    browser=next((p for p in candidates if p and Path(p).is_file()),None)
    if not browser: raise RuntimeError("Set CHROME_BIN to Chrome, Chromium or Edge to render the PDF")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        dest=Path(tmp)/"AirBeam_Report.pdf"
        cmd=[browser,"--headless","--disable-gpu","--disable-extensions","--no-first-run","--no-default-browser-check",
             "--disable-background-networking","--no-pdf-header-footer","--print-to-pdf="+str(dest),"--user-data-dir="+str(Path(tmp)/"profile"),doc.as_uri()]
        proc=subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=90)
        if proc.returncode or not dest.is_file():raise RuntimeError(proc.stderr.decode(errors="replace")[-1500:])
        from pypdf import PdfReader
        pages=PdfReader(dest).pages
        if len(pages)!=8 or any(f"{i} / 8" not in page.extract_text() for i,page in enumerate(pages,start=1)):
            raise ValueError(f"PDF pagination check failed ({len(pages)} pages)")
        shutil.copyfile(dest,doc.with_suffix(".pdf"))
    print("Wrote eight-page PDF and standalone HTML.",flush=True)


if __name__=="__main__":
    pdf(build())
