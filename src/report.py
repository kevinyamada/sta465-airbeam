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


def gap_strip(pc):
    gap = pc.pm - pc.same_hour
    if not gap.notna().all():
        raise ValueError("Incomplete station matches")
    parts = [("Below", gap.lt(0)), ("Equal", gap.eq(0)), ("Above", gap.gt(0))]
    bars = "".join(f'<span style="width:{100*m.mean():.5f}%">{word} {100*m.mean():.1f}%</span>'
                   for word, m in parts)
    return ('<figure><div class="strip">'+bars+'</div><figcaption>Figure 4. Share of all personal '
            'readings below, equal to or above the downtown reading for the same hour.</figcaption></figure>')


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
    intro=f"""<p class="deck">Across nine walks, my AirBeam and the downtown monitor both averaged 4.44 µg/m³ of fine particulate matter (PM2.5). On individual trips they differed by nearly 3 µg/m³.</p>
    <div class="metrics">{metric(f"{u['mean']:.2f}","Personal mean · µg/m³")}{metric(f"{u['station']:.2f}","Downtown reference · µg/m³")}{metric(f"{s['mean'].min():.2f}–{s['mean'].max():.2f}","Range of session means · µg/m³")}</div>
    <p>The two largest differences came just hours apart on October 7. My midday walk averaged {abs(s.gap.iloc[5]):.2f} µg/m³ below the monitor and my late-afternoon walk averaged {s.gap.iloc[6]:.2f} above it.</p>"""
    intro+=fig("session_comparison","Figure 1. Each pair compares the AirBeam session mean with the downtown average for the same recorded seconds. Sessions are ordered by Toronto time.",1.95)
    intro+="<h3>Personal sampling sessions</h3>"
    intro+=table(["Session","October","Local start–end","Readings","Mean","Median","Peak","Station","Gap"],
      [[r.session,r.date[-2:],r.start[:5]+"–"+r.end[:5],f"{r.n:,}",f"{r.mean:.2f}",f"{r.median:.0f}",f"{r.peak:.0f}",f"{r.station:.2f}",f"{r.gap:+.2f}"] for r in s.itertuples()],"tight")
    intro+=f"""<p class="small">All concentrations and differences are in µg/m³. Gap is AirBeam minus station. Peaks are single readings. Each reading counts equally in the overall mean. Giving each trip equal weight changes the gap to {u['equal_session_gap']:+.2f} µg/m³.</p>
    <div class="note"><b>Predicting campus air.</b> The previous hour’s downtown reading helped explain day-to-day changes. The added value of location was less certain. On seven October dates, giving the model indoor and outdoor labels reduced its average daily error by 14%. The instructor walks still lack these labels.</div>"""
    pages.append(page(1,"Personal exposure and campus prediction","Air quality along campus routes",intro))

    locations=f"""<p class="deck">The October export covers three days and {u['session_minutes']:.0f} elapsed minutes of sampling. I carried the sensor on my usual walks to class and meetings. The routes followed my daily routine. Repeated routes let me compare times of day, but my schedule links location to time.</p>"""
    locations+=fig("nine_routes","Figure 2. Each map has the same extent, with north up. Dots are 10-second average locations and concentrations. An open circle marks the start and a cross marks the end. Arrows in S1 and S7 locate the peaks discussed on page 3. Colours saturate at 15 µg/m³. Grey lines are City of Toronto streets.",5.10)
    locations+="""<p class="small">The original title for S3 is “Oct6 class”. Its timestamp places it on October 7 in Toronto. S8 and S9 both name Robarts, and their GPS tracks share an endpoint.</p>
    <h3>How the trips compare</h3>
    <p><b>October 5.</b> S1 gives an early-afternoon outdoor reference. S2 extends the comparison later in the day and farther east. <b>October 7.</b> S3 captures the early class trip. S4 crosses northern campus and has a brief rise to 23 µg/m³. S5 and S6 cover a similar diagonal in opposite directions, allowing a morning–midday comparison. S7 is the shortest walk and has the highest mean.</p>
    <p><b>October 10.</b> S8 measures the trip toward Robarts. S9 starts at the earlier endpoint and travels back along a similar route. Their means differ by 0.60 µg/m³, with both trips matched to a station value of 3. These comparisons describe the recorded itinerary. Nighttime, indoor routines and time between trips fall outside the observed sample.</p>"""
    pages.append(page(2,"Aim 1 · Sampling design","Where the recordings took place",locations))

    peaks=f"""<p class="deck">October 7 had the highest daily mean, 6.13 µg/m³. The October 5 and 10 means were 2.35 and 2.82. Downtown means for the same dates were 5.96, 2.54 and 3.00 respectively.</p>"""
    peaks+=fig("nine_traces","Figure 3. Solid lines show personal one-minute means. Dashed lines show the matched downtown clock-hour concentration. Each panel uses the same time and concentration scales. Short first and last minutes use the available readings.",3.62)
    peaks+=f"""<h3>Two peaks with different evidence</h3>
    <p><b>S1, October 5 at 13:10:46.</b> The outdoor reading reached 30 µg/m³ about {evidence.peak_distance_m.iloc[0]:.0f} m from the St George Street centreline. The 61-second window centred on it averaged {evidence.around_peak_mean.iloc[0]:.2f}. The full session averaged {s['mean'].iloc[0]:.2f}. Roadside emissions or resuspended dust are plausible explanations for a brief local rise.</p>
    <p><b>S7, October 7 at 17:09:55.</b> The reading reached 46 µg/m³. The surrounding 61 seconds averaged {evidence.around_peak_mean.iloc[6]:.2f}. Across S7, {int(evidence.above20.iloc[6])} readings exceeded 20. The peak was about {evidence.peak_distance_m.iloc[6]:.0f} m from the nearest mapped arterial, Yonge Street, in a section whose setting was unconfirmed. A short plume could explain the cluster of high readings. On this trip the average near arterial roads was actually lower than farther away, so attributing the peak to traffic would be speculative.</p>
    <p><b>Repeated routes.</b> S5 and S6 followed a similar path in opposite directions. My mean fell from 5.89 to 5.51 µg/m³ while the monitor rose from 5.00 to 7.98. That divergence is consistent with a change in the downtown background that did not reach my route at the same time. A difference in wind or in the two sensors’ responses could also explain it.</p>
    <p><b>Road proximity across sessions.</b> In {int((evidence.near_minus_far>0).sum())} of 9 sessions, mean PM2.5 was higher within 25 m of a major or minor arterial centreline than at least 75 m away. Differences ranged from {evidence.near_minus_far.min():+.2f} to {evidence.near_minus_far.max():+.2f} µg/m³. These comparisons give equal weight to occupied minute-by-50 m cells. Time of day, route choice, road width and GPS error all limit source attribution.</p>"""
    pages.append(page(3,"Aim 1 · Variation and possible sources","What changed along the way",peaks))

    perbody=f"""<h3>Personal exposure and the downtown monitor</h3>
    <p>Ontario station 31130 measures outdoor air at 55 John Street. I carried the AirBeam on each trip. I matched {len(pc):,} readings to just {u['hours']} Toronto station hours. Consecutive seconds share an hourly reference and often the same local conditions. Treating them as independent would overstate the precision.</p>
    {gap_strip(pc)}
    <p>My mean absolute difference from the monitor was <b>{(pc.pm-pc.same_hour).abs().mean():.2f} µg/m³</b> per reading. Positive and negative differences largely cancelled in the overall mean.</p>
    <p>Shifting the reference one hour earlier changes the overall difference to {u['prior_gap']:+.2f} µg/m³. Using the next hour gives {u['next_gap']:+.2f}. The close match depends on the hour I use. The monitor is several kilometres from parts of the route and averages over an hour.</p>
    <h3>Where the indoor/outdoor labels came from</h3>
    <p>I was outdoors throughout my on-campus sampling. The {a['matched']:,} readings identified in the course’s campus extract therefore have an outdoor label. The remaining {len(pc)-a['matched']:,} have an unknown setting. The personal data table carries the label, its source, an indoor-setting field and a separate building-outline comparison. No personal indoor interval was documented.</p>
    <p>The confirmed outdoor subset averaged {checked.pm.mean():.2f} µg/m³, versus {checked.same_hour.mean():.2f} at the station for the same seconds. A personal indoor–outdoor contrast cannot be estimated from this export.</p>
    <h3>Can a spatial model predict another trip?</h3>
    <p>The personal model learns a smooth location effect from {a['personal_bins']} occupied minute-by-50 m cells, plus time, setting and the station’s earlier reading. I withheld whole sessions to compare the two spatial fits. For a harder check I withheld all trips on one date at a time.</p>"""
    perbody+=table(["Model","Hold out one session","Hold out one date"],cvtable(["personal_sessions","personal_days"],"all",["mean","spatial","station_context","station_spatial"]))
    perbody+=f"""<p class="small">Root mean squared error (RMSE) in µg/m³ penalizes large misses. I calculated it separately for each withheld group and averaged across nine sessions or three dates.</p>
    <p>Among the spatial fits, including the station lowered session RMSE from {val('personal_sessions','all','spatial'):.2f} to {val('personal_sessions','all',per):.2f}. The model without location did slightly better ({val('personal_sessions','all','station_context'):.2f}). When a whole date was withheld, even the training mean beat the spatial fit ({val('personal_days','all','mean'):.2f} versus {val('personal_days','all',per):.2f}). Three days offer little evidence that a location effect will persist.</p>
    <h3>What the sensor log could not establish</h3><p>Field photos or timed notes could identify traffic stops, active construction, visible smoke or shelter. Wind, humidity, inlet position and a period beside the reference monitor would help distinguish environmental changes from sensor response. Without a timed activity log, the source of an individual peak remains uncertain.</p>"""
    pages.append(page(4,"Aim 1 · Exposure model","Predicting a personal route",perbody))

    campus=f"""<p class="deck">Across 28 sampled dates, the pooled campus data support a model for a location, time and reported indoor/outdoor setting.</p>
    <div class="metrics">{metric(f"{a['class_rows']:,}","Rows in the class release")}{metric(f"{a['campus_rows']:,}","Rows after the personal-data merge")}{metric(f"{a['campus_bins']:,}","Occupied time–location–setting cells")}</div>
    <p>For the initial campus analysis, the class release contained PM2.5, timestamps and GPS throughout. It lacked an indoor/outdoor label on {a['class_missing']['indoor']:,} rows ({100*a['class_missing']['indoor']/a['class_rows']:.1f}%). PM1 was missing on 11,686 rows. PM10, temperature and humidity were each missing on 240,193. I excluded these channels because the instructor provides only time, location and setting.</p>
    <p>Matches used the timestamp, coordinates rounded to six decimals and PM2.5. All {a['matched']:,} matches shared the UTC clock from my export and received Toronto local time. Of the unmatched personal readings, {a['added']} were inside the convex hull of the class locations and joined the campus training data. The other {a['outside']:,} were used for personal analysis only. The hull approximates the sampled footprint.</p>"""
    campus+=fig("campus_maps","Figure 5. A shows raw sampling density. B and C show fitted scenarios for November 11 at noon, using the 11 a.m. station value of 13 µg/m³. Both use the same colour scale. Predictions are drawn within the sampled hull and within 150 m of an observed location. The hypothetical indoor scenario spans the same grid as the outdoor one.",2.35)
    campus+="""<h3>What the class recorded</h3>
    <p>After merging, 40,207 indoor readings averaged 2.42 µg/m³, 51,459 outdoor readings averaged 5.04, and 165,068 unlabelled readings averaged 6.39. These are sampling-weighted summaries across different routes and days. The higher mean for unlabelled records suggests that dropping them could change which conditions the model learns. Different routes and times also prevent a causal interpretation of the indoor–outdoor contrast.</p>
    <p>Building outlines gave a useful check on GPS. Of 2,267 indoor-labelled analysis cells, 481 lay at least 10 m inside a footprint and 215 at least 10 m outside. The remaining 1,571 lay near an edge. GPS drift near walls makes building outlines an unreliable substitute for field labels.</p>"""
    campus += """<div class="note"><b>What the maps can tell us.</b> Comparing B with C holds the time and station reading fixed, so their difference is the model’s response to the setting label. Smooth colours in sparsely sampled areas reflect interpolation. A specific room could differ substantially from the indoor surface.</div>"""
    pages.append(page(5,"Aim 2 · Campus coverage","Building the campus dataset",campus))

    trial=f"""<p class="deck">On seven later class dates, the spatial model with the downtown reading had a mean daily RMSE of {val('campus_later_days','labelled',model):.2f} µg/m³, compared with {val('campus_later_days','labelled','mean'):.2f} for the training mean.</p>
    <p>I left out each of the first 21 dates in turn. Of these, 19 had labelled cells for scoring. I chose between the two spatial regressions on development RMSE, then fitted the selected model on all 21 dates and evaluated it on seven reserved dates in November. The other three rows are benchmarks. Holding out dates keeps adjacent seconds on a trip together.</p>"""
    trial+=table(["Model","Development RMSE","Later-date RMSE","Later-date MAE"],
         [[TITLES[m],f"{val('campus_development','labelled',m):.2f}",f"{val('campus_later_days','labelled',m):.2f}",f"{val('campus_later_days','labelled',m,'mae'):.2f}"] for m in TITLES])
    trial+="""<p class="small">Each date has equal weight. Both RMSE and mean absolute error (MAE) use labelled cell means in µg/m³. The later dates contain 1,289 such cells representing 34,562 readings.</p>"""
    trial+=fig("held_days","Figure 6. A compares errors on each reserved date. B groups residuals by distance within the same hour and setting, including unknown settings. Dots show half the average squared difference between paired cell residuals. Lines span distance bins.",2.30)
    comp=diff["station_context"]
    trial+=f"""<h3>How much did location add?</h3>
    <p>Adding location to the station, time and setting model lowered mean daily RMSE by {abs(comp['mean']):.2f} µg/m³. It improved {comp['days_better']} of seven individual dates. A paired date bootstrap gave a 95% interval of {comp['lo']:+.2f} to {comp['hi']:+.2f} for spatial minus nonspatial error. The interval spans zero. Seven dates, some adjacent, give limited evidence for a consistent gain.</p>
    <p>Holding out east, central and west areas with a 150 m buffer gave labelled-cell RMSE of {val('campus_areas','labelled',model):.2f}. On later dates, indoor RMSE was {val('campus_later_days','indoor',model):.2f} and outdoor RMSE was {val('campus_later_days','outdoor',model):.2f}. Predictions averaged {abs(val('campus_later_days','indoor',model,'bias')):.2f} µg/m³ below the indoor observations. Residuals were more alike within 100 m than at 750–1,000 m. Local sources or differences between routes could account for the remaining spatial pattern.</p>
    <p>Classmates’ timestamps omitted the time zone. Treating all unverified clocks as UTC instead of Toronto time raised later-date labelled RMSE to {val('campus_UTC_sensitivity','labelled',model):.2f}. I used Toronto time except for my known UTC records.</p>"""
    pages.append(page(6,"Aim 2 · Held-out performance","Testing the baseline on later dates",trial))

    release = data("walk_audit.json")
    coverage = pd.read_csv(RES/"walk_coverage.csv")
    estimates = pd.read_csv(ROOT/"submission/predictions.csv")
    means = estimates.groupby("date").pm2_5_prediction.mean()
    checks = pd.read_csv(RES/"walk_validation.csv")
    errors = checks.groupby("settings").rmse.mean()
    daily = checks.pivot(index="day", columns="settings", values="rmse")
    wins = int((daily.provided < daily.hidden).sum())
    scenarios = pd.read_csv(ROOT/"experiments/factor_screen/walk_scenarios.csv")
    if not scenarios.row_zero_based.equals(pd.Series(range(len(estimates)))):
        raise ValueError("Scenario order changed")
    if not (scenarios.Unknown == estimates.pm2_5_prediction).all():
        raise ValueError("Update the walk table and setting policy for the revised release")
    gap = (scenarios.Outdoor - scenarios.Indoor).abs()
    gap_by_date = gap.groupby(estimates.date).mean()
    walks = f"""<p class="deck">The instructor supplied {release['rows']:,} rows across ten dates. Indoor and outdoor labels are pending, so I used the fit for unlabelled readings. The actual prediction error is unknown.</p>
    <h3>How much could the missing labels matter?</h3>
    <p>I scored the same {int(checks[checks.settings.eq('provided')].readings.sum()):,} labelled October class readings twice, fitting only on earlier days. Supplying the setting reduced mean daily RMSE from <b>{errors.hidden:.2f} to {errors.provided:.2f} µg/m³</b> and helped on {wins} of seven dates. October 6 was the exception. This development check uses individual readings. Page 6 evaluates the original regression on averaged cells.</p>
    <p>For each instructor row I also asked how far apart indoor and outdoor predictions would be at exactly the same time and location. The average absolute difference was {gap.mean():.2f} µg/m³, largest on November 17.</p>"""
    walks += table(["Date", "Rows", "Training days", "With station", "Mean prediction", "Setting gap"],
                   [[pd.Timestamp(r.date).strftime("%b %d"), f"{r.rows:,}", r.train_dates,
                     f"{r.prior_station:,}", f"{means.loc[r.date]:.2f}", f"{gap_by_date.loc[r.date]:.2f}"]
                    for r in coverage.itertuples()], "walk-table")
    walks += f"""<p class="small">The last two columns show the mean provisional prediction and the mean absolute indoor–outdoor difference in µg/m³. The gap measures sensitivity to the setting. Only observed outcomes can establish accuracy.</p>
    <h3>Which observations could enter the fit?</h3>
    <p>I excluded all instructor dates, including September 30, which also appears in the training file. I also excluded the seven reserved class dates. Only earlier course records were eligible. The first walk therefore relies on just two training days. I used time and GPS alone to locate my records in the class file, correct their UTC times and apply my outdoor labels.</p>
    <p>The previous hour’s downtown observation was available for {release['station_covered']:,} rows. On November 27, three missing hours affected {release['rows']-release['station_covered']:,} rows. I used the spatial fit without a station term for these. The historical archive gives no original publication times, so a live forecast might have had less information.</p>
    <div class="note"><b>Model choice.</b> I compared 129 alternatives on October 5–8, including weather, traffic and seasonal predictors. None of the four shortlisted alternatives consistently improved on the local model on October 9, 10 and 12 across ordinary forecasts, a longer time gap, a station outage and withheld areas. I kept the local model. These dates were already part of development.</div>
    <h3>What remains uncertain</h3>
    <p>With settings hidden, weighting the indoor and outdoor estimates by a predicted probability of being indoors lowered daily RMSE from 3.38 to 2.55 µg/m³ on those three later October dates under ordinary conditions. I noticed this result after reviewing the comparisons. It was outside the shortlist and needs a fresh test before I would use it.</p>"""
    pages.append(page(7, "Aim 2 · Instructor walks", "Predictions for the ten sampling dates", walks))

    last="""<h3>Prediction equation</h3>
    <p>The training response is mean PM2.5 within a 50 m square, local minute and setting. For my personal model I also keep sessions separate. Longitude and latitude are converted to east and north metres around 43.664° N, 79.395° W. Each occupied cell has equal weight. This limits the weight of a sensor that remains still and reports every second. For prediction I evaluate the fitted surface at each supplied coordinate and time.</p>
    <p>The ridge regression adds an intercept, daily sine/cosine terms at one and two cycles per day, a weekend indicator, indoor and outdoor indicators, and 49 Gaussian distance weights on a fixed 300 m lattice. A point’s weight at centre <i>c</i> is exp(−distance² / (2 × 280²)). Nearby observations therefore share more location information. I subtract the training median from the previous hour’s station reading and divide by five. I allow its slope to vary by setting. A missing value gets the median and a missingness indicator. Penalties are 15 for campus and 5 for personal fits. Predictions are truncated at zero.</p>
    <p>When the station value is unavailable, a separately fitted time, setting and location model supplies the prediction. Figure 5 illustrates the original regression refitted on all class dates. The separate walk models on page 7 use only eligible earlier dates.</p>
    <h3>Local adjustment for the instructor walks</h3>
    <p>The final regression adds a second copy of the design columns active only for missing settings. The unlabelled fit can therefore lie outside the range between the two labelled predictions. It reflects which records lack labels. For a known setting, I subtract the mean training residual for its hour and setting from each residual, then average by day and 50 m cell. This limits the effect of a temporary rise in PM on the estimated location effect.</p>
    <p>For each earlier day, the nearest cell with the same setting within 75 m contributes a residual with weight <i>w</i> = exp(−distance² / (2 × 50²)). The correction is Σ(<i>w</i> × residual) / (3 + Σ<i>w</i>). With no suitable neighbour or no setting, the correction is zero. I apply this correction to the nonnegative regression estimate and again truncate at zero.</p>
    <h3>Interpreting performance</h3>
    <p>Only two earlier sampling dates informed September 30. Applying labels can move estimates in either direction. A fair test would compare predictions with measurements on the same rows, report both overall and per-date errors, and separate indoor from outdoor performance. A long walk should not decide whether a model works across days.</p>
    <h3>Data, methods and reproducibility</h3>
    <ol>
      <li>Kevin Yamada. AirCasting PM2.5 export, October 5–10, 2026. Nine session IDs, UTC timestamps and GPS coordinates. I recorded my usual routes to class and meetings and confirmed that the campus segments were outdoors.</li>
      <li>Y. Junglee and the STA465 class. <a href="https://github.com/yovnajunglee/AirBeam-Fall2026/tree/34e94bccb4e63eb50567c7e613aaac7b532b0e11">Fall 2026 training data</a> and <a href="https://github.com/yovnajunglee/AirBeam-Fall2026/tree/e9c93a302c3824e2689cfe09589c63bcbbe64bdd/data">instructor locations and times</a>.</li>
      <li>Ontario Ministry of the Environment, Conservation and Parks. <a href="https://www.airqualityontario.com/history/station.php?stationid=31130">Toronto Downtown monitoring station, 55 John St.</a> Hourly PM2.5 tables use local clock labels. Recent data are provisional.</li>
      <li>City of Toronto Open Data. <a href="https://open.toronto.ca/dataset/toronto-centreline-tcl/">Toronto Centreline</a> and <a href="https://open.toronto.ca/dataset/topographic-mapping-building-outlines/">Topographic Mapping – Building Outlines</a>. WGS84 extracts clipped to the study neighbourhood.</li>
      <li>Roberts et al. (2017). <a href="https://doi.org/10.1111/ecog.02881">Cross-validation strategies for data with temporal and spatial structure</a>. <i>Ecography</i>, 40, 913–929. US EPA (2022). <a href="https://www.epa.gov/air-sensor-toolbox/how-use-air-sensors-air-sensor-guidebook">The Enhanced Air Sensor Guidebook</a>.</li>
    </ol>
    <p class="small">The archive includes both fitted models, the scoring code, personal session summaries and the provisional predictions. Concentrations throughout are PM2.5 in micrograms per cubic metre.</p>"""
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
