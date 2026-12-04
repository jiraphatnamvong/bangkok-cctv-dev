# Video script (English) — at most 15 minutes

Use with `slides.pdf` (21 slides). Every number comes from `docs/findings.md` and matches the slides. **Don't improvise new numbers.**
This is a line-by-line translation of the Thai script, [`video_script_th.md`](video_script_th.md). **If the two disagree, the Thai one is right.**

## How to use this script

- **One bullet = one spoken sentence.** No need to learn it word for word; say it your own way, but keep the numbers exactly as written.
- **The script says "we" throughout.** Adjust the tone to how you normally talk.
- **👉 marks what to do on screen** (change slide, point at a chart). Don't read it aloud.
- **Rehearse alone with a timer.** If you run over, cut the bullets marked *(can cut)* first.
- **Pronunciation:** ρ = "rho" · AUC = "A-U-C" · YOLO = "YO-lo" · CLIP = "clip"

## Who speaks where

| Time | Slides | Speaker | Topic |
|---|---|---|---|
| 0:00–1:00 | 1–2 | Kongpob | Opening and the three questions |
| 1:00–4:45 | 3–5 | **Jiraphat** | **Main workflow**: raw data → scraping → the whole pipeline |
| 4:45–7:00 | 6–7 | Nontapat | How accurate the vehicle counts are, and the city's rhythm |
| 7:00–9:30 | 8–11 | Phatthapol | Rain |
| 9:30–11:00 | 12–14 | Kongpob | Places |
| 11:00–12:15 | 15–17 | Khetsopon | Complaints |
| 12:15–14:00 | 18 | Tanakrit | Dashboard demo (screen recording) |
| 14:00–14:40 | 19–20 | Kongpob | So what, limits and next steps |
| 14:40–14:50 | 21 | everyone | Thank you |

---

## 1 · Kongpob — opening (0:00–1:00)

### Slide 1 · Title
- Hi everyone, we're the group behind the Bangkok CCTV project for Data Science and Data Engineering.
- Our project is called *What makes Bangkok jam? And does anyone notice?*
- Put simply: what makes Bangkok's traffic jam, and does anyone actually notice?

### Slide 2 · Three big numbers
- Our starting data is photos from 100 BMA CCTV cameras, taken every ten minutes for the week of 25 to 31 August.
- That's **61,319 photos** in total.
- We had a computer-vision model count the vehicles in every photo, which gave **572,979 vehicles**.
- Then we compared them with **46,246 complaints** from Traffy Fondue.
- We asked three questions 👉 *point at each word*
  - *When* — when does traffic change, especially when it rains?
  - *Where* — do the things around a camera, like schools, malls and markets, make a difference?
  - *Does anyone notice?* — do the things people complain about match what the cameras see?
- But before the answers, we need to explain how we turned sixty-thousand-odd photos into numbers.

---

## 2 · Jiraphat — main workflow (1:00–4:45)

### Slide 3 · The raw data (about 1 minute)
- This part covers our main workflow, from raw photo files to tables ready for analysis.
- We start with the raw data. The photos are tiny, just 352 by 288 pixels.
- Some vehicles far away are only ten pixels wide.
- And not every photo is a good one 👉 *point at each photo*
  - At night in the rain, lights reflect all over the road.
  - In a storm the lens gets soaked.
  - A camera goes offline and sends a colour-bar test card instead.
  - A JPEG that didn't finish downloading, so the bottom half turns green.
  - A camera whose on-screen clock says it's 1970.
- Another thing: there's no table saying which camera a photo came from or when it was taken. It's all hidden in the file name.
- *(can cut)* The middle of the file name is a Thai place name that sometimes contains underscores, so we read the camera number from the start of the name and the date and time from the end. That way every file can be read.

### Slide 4 · The scraped data (about 1 minute)
- Besides the photos, the brief asks us to scrape at least three extra sources. We used four 👉 *point at each row*
  - **Open-Meteo** — hourly rainfall for the grid square the camera sits in, matched by camera and hour.
  - **Open-Meteo air quality** — hourly PM2.5, NO2 and AQI.
  - **OpenStreetMap** — 7,682 places such as train stations, bus stops, schools, malls and markets, used to count what's within 500 metres of each camera.
  - **Traffy Fondue** — every complaint in Bangkok, with its type, location, time reported and time closed, matched by a 500-metre radius and by time.
- There's one problem from the scraping we want to share 👉 *point at the box at the bottom*
  - Traffy moved its API on 6 November.
  - With the new API, if you ask for the next page with the usual `offset`, it just sends back null, with no error.
  - The total it reports is also lower than the real number. If we'd trusted it, we'd have had incomplete data without knowing.
  - So we used `p_offset` and kept asking until we got a page shorter than normal. Only then did we know we really had everything.

### Slide 5 · How the parts connect (about 1.5 minutes)
- Now we put it all together. This slide is the overview of how each part connects.
- The top row is the photo side, starting from the zip file the course gave us 👉 *point along the top row from left to right*
  - **Step 1 Ingest** — read the file name to get the camera number and time, giving a table with one row per photo.
  - **Step 2 Quality** — measure the brightness, sharpness and size of every photo, to catch offline cameras, broken files and frames that are too dark.
  - We don't delete any photo, we only flag it. In the end **99.1 percent** are usable 👉 *point at the number*
  - *(can cut)* We also used OCR to read the clock in each photo and check it against the time in the file name. Most match, but some cameras' clocks are wrong themselves, like the one saying 1970, so we trust the time in the file name.
  - **Step 3 Detect** — YOLO11x finds a box around every vehicle in every photo. It takes about **35 minutes** on a laptop GPU.
  - **Step 3b** — CLIP scores whether the road in each photo is wet or dry.
- The bottom row 👉 *point at the bottom row*
  - Green is the scraped data.
  - Everything comes together at **step 4 Join**, matched by camera, time and place, giving a main table with one row per photo.
  - It's stored in a single DuckDB file, and both the notebooks and the dashboard read from these same tables, so the numbers always agree.
- The colour key shows which course component each box belongs to 👉 *point at the colour key at the bottom*
  - Blue = data engineering
  - Green = web scraping
  - Navy = data science, leading to the insights
  - Orange = BI dashboard
- All of this runs with one command, `python -m pipeline.flow`.
- Prefect runs each step in order. Steps that don't depend on each other, like the downloads, run at the same time, and if a download fails it retries on its own.
- *(can cut)* We also built an Airflow DAG, and there are **10 unit tests** checking that each step still works 👉 *point at the number*
- But how far can we trust the model's numbers? That's the next part.

---

## 3 · Nontapat — how accurate the counts are, and the city's rhythm (4:45–7:00)

### Slide 6 · How accurate is the model? (about 1.5 minutes)
- Before we analyse vehicle counts, we need to know how accurate the model is.
- We picked 39 photos at random, had a person count the vehicles by hand, and compared that with YOLO.
- For cars, Spearman's ρ is **0.86** 👉 *point at the chart on the right*
- That means if you sort the photos from empty to packed, the model sorts them almost the same way a person does.
- But the counts come out low: the model finds about **75 percent** of the cars a person counts.
- It both over-counts and under-counts 👉 *point at the two photos on the left*
  - In the left photo, the model counted 10 and the person counted 6.
  - In the middle photo, the model counted 13 but the person counted 20.
- Along the way we hit three problems specific to Bangkok.
  - **Riders, not vehicles** 👉 *point at the caption under the left photo* — in photos this small, the model often sees the rider but not the motorbike. So our rule is: a person who isn't sitting on a vehicle the model found counts as one motorbike.
  - **Pickups, not trucks** 👉 *point at the caption under the middle photo* — the model learned from photos with few pickups, so it tends to call a pickup a truck. So a truck box smaller than 2 percent of the photo counts as a car.
  - **The counts are a lower bound** 👉 *point at the text on the right* — small vehicles far away get missed, so our numbers are below the true count.
- That's why every analysis compares each camera only with itself.
- That is, we ask whether it's busier or quieter than that camera's normal. We never compare raw counts from different cameras directly.

### Slide 7 · The city's rhythm (about 45 seconds)
- Once each camera is compared with itself, the city's rhythm comes out clearly.
- This chart shows traffic relative to each camera's normal level. The dashed line is one times, or normal.
- Weekdays have two peaks 👉 *point at the blue line*
  - 7:30 in the morning, **35 percent** above normal.
  - 5 pm, **54 percent** above normal.
- Weekends start late 👉 *point at the orange line*
  - At 6 am traffic isn't even half of normal yet.
  - And there's no evening peak at all.
  - *(can cut)* 90 percent of cameras are quieter at the weekend.
- That's the city's baseline. Now let's see how it changes when it rains.

---

## 4 · Phatthapol — rain (7:00–9:30)

### Slide 8 · Part 1 · Rain
- The first part, *When*, is about rain. The question is: what do storms do to traffic?

### Slide 9 · The weather data misses the storms, but the cameras see them (about 50 seconds)
- The most direct way is to compare with rain data from Open-Meteo 👉 *point at the top chart*
- But that data comes from a weather model with a resolution of about 9 kilometres. It says there's light drizzle almost every afternoon.
- By that count, 25 percent of all hours have rain, which tells us nothing about whether the junction where a camera stands is actually wet.
- And when we compare it with vehicle counts, we see no clear effect on motorbikes.
- So we made the cameras the rain gauge instead.
  - We used CLIP, a model that can tell which sentence a photo matches better, like "a wet road in the rain" or "a dry road under a clear sky".
  - Checked against 36 photos labelled wet or dry by hand, it gets an AUC of **0.96**.
- The cameras see a completely different picture: a few heavy storms 👉 *point at the bottom chart*
- For example, on Saturday 29 August at 3 pm, **91 percent** of cameras saw a wet road.

### Slide 10 · A third of the motorbikes disappear (about 55 seconds)
- Once we know which photos show a wet road, we make a fair comparison.
  - Same camera, same hour.
  - Weekdays against weekdays, weekends against weekends.
- Because if you compare 4 pm in the rain with 8 am in the dry, you can't tell whether the difference is the rain or the rush hour.
- The result:
  - Motorbikes drop by **37 percent**, about a third 👉 *point at the orange bar*
  - Buses and trucks drop by 18 percent 👉 *point at the green bar*
  - Cars drop by only 10 percent 👉 *point at the blue bar*
- The black lines are 95 percent confidence intervals. For motorbikes it runs from minus 46 to minus 27, far from zero.
- So how do we know it isn't just the camera seeing less clearly in the rain? 👉 *point at the grey bar*
  - Image sharpness drops by only 4 percent.
  - Cars, which are big and easy to see, drop by only 10.
  - But motorbikes drop three times as much as cars.
- So motorbike riders really do leave the road. It's not that the camera can't see them.

### Slide 11 · How fast do they disappear? (about 40 seconds)
- The next question is: how fast do they disappear?
- We found **338** moments when a road went from dry to wet, and stacked them on top of each other, with zero as the moment the road turns wet.
- In the first 20 minutes, motorbikes drop straight away by **17 percent** 👉 *point at the orange line*
- Then they gradually come back to normal in about an hour.
- Cars hardly move at all 👉 *point at the blue line*
- In short, rain doesn't add more cars. It makes motorbike riders pull over to shelter or switch to another way of travelling.
- Now let's change the question from when to where.

---

## 5 · Kongpob — places (9:30–11:00)

### Slide 12 · Part 2 · Places
- The second part, *Where*: do schools, malls and train stations affect the traffic around them?

### Slide 13 · Three kinds of road (about 35 seconds)
- We let the data group the cameras itself with k-means, based on the shape of each camera's weekday traffic curve. That gave three kinds of road.
  - **Morning peak**, 21 cameras: at 7 am traffic is 1.6 times the daily average 👉 *point at the blue line*
  - **Evening peak**, 8 cameras: at 5 pm it shoots up to 2.1 times 👉 *point at the orange line*
  - **Busy all day**, the majority with 71 cameras: a fairly flat curve 👉 *point at the green line*

### Slide 14 · Places set the vehicle mix, not the timing (about 55 seconds)
- Now the question: can what's around a camera explain these patterns?
- We wrote down our hypotheses before looking at the data, then tested them one by one.
- The stories that sounded true turned out not to be 👉 *point at the grey dots*
  - Having a school nearby doesn't make the morning peak stronger. ρ is almost zero.
  - Having a mall or market nearby doesn't make weekends significantly busier.
  - Having a train station nearby doesn't mean more motorbikes.
- What places really do explain is the **mix of vehicles** 👉 *point at the orange dots*
  - Cameras with lots of markets and bus stops around them have a higher share of motorbikes, ρ about 0.35 and 0.34.
  - And this stays significant even after the Holm correction for multiple tests.
- So why does nothing else show up?
  - 62 percent of the cameras are on arterial roads or bigger, where most vehicles are just passing through.
  - That through-traffic drowns out the effect of whatever is beside the road.

---

## 6 · Khetsopon — complaints (11:00–12:15)

### Slide 15 · Part 3 · Complaints
- The last part, *Does anyone notice?*: do people's complaints match what the cameras see?

### Slide 16 · Timing: it matches (about 35 seconds)
- We split this into two questions. First, does the timing match? The answer is **yes**.
- The orange bars are the number of traffic complaints each hour 👉 *point at the orange bars*
- The blue line is the traffic from the cameras 👉 *point at the blue line*
- They rise and fall together, peaking at 7 to 8 am and 4 to 5 pm, with ρ of **0.56**.
- So people report problems while they're stuck on the road.

### Slide 17 · Place: it doesn't match (about 50 seconds)
- Second, does the place match? Here the answer is **no**.
- The cameras on the busiest roads don't have more complaints within 500 metres than anywhere else. ρ is only **0.08**, barely different from zero 👉 *point at the top grey dot*
- What really tells you where complaints pile up is **people** 👉 *point at the three blue dots*
  - A mall nearby, ρ 0.51
  - A train station, ρ 0.47
  - A market, ρ 0.41
- Because lots of people pass through those places, lots of people see problems and report them.
- And once those complaints come in, footpath complaints on these big roads take about **15 days** to close, compared with about 7 days elsewhere 👉 *point at the text at the bottom*
- You can explore everything we've shown in our dashboard.

---

## 7 · Tanakrit — dashboard demo (12:15–14:00)

**Before recording**
- Have `streamlit run dashboard/app.py` open in the browser, zoom 90 %, full screen.
- Turn off all notifications.
- Practise clicking through the steps below at least once until it's smooth.
- If the numbers on screen during recording don't match the script, say the numbers on screen.

### Slide 18 · Introduction (about 10 seconds)
- Our dashboard is built with Streamlit and has six tabs: Overview, one tab for each of the three questions, Camera explorer, and Data & pipeline.
- Let's open the real thing 👉 *switch to the browser*

### Overview tab (about 25 seconds)
- The first page is the Overview. At the top are the summary numbers.
  - 60,766 usable photos
  - 572,979 vehicles counted
  - The busiest hour is 5 pm
- The map shows all 100 cameras.
- If we switch the map to show whether each camera is busier or quieter than normal 👉 *change the map colour to "Busier / quieter than normal"*
- and pick only 5 to 6 pm on weekdays 👉 *set Hours = 17–18 and Day type = Weekday*
- the map turns orange across almost the whole city. That's the evening rush hour we saw in the chart earlier.

### When: rain tab (about 25 seconds) 👉 *open the tab*
- The top chart is the share of cameras seeing a wet road each hour. Saturday's storm stands out clearly.
- Below it are the fair-comparison results with confidence intervals, and the chart of how fast motorbikes disappear.
- This tab always uses every day; the filters at the top don't apply, and the page says so.

### Camera explorer tab (about 35 seconds) 👉 *open the tab → pick camera 26 → slide to Sat 29 Aug 16:15*
- In the last tab you can pick any camera and step through its photos one by one.
- This is camera 26 during Saturday's storm, at 4:15 pm.
- You can see the boxes the model drew around each vehicle 👉 *point at the boxes around the vehicles*
- Below are the numbers for this photo 👉 *point at the caption under the photo*
  - 10 cars, 5 motorbikes, 1 bus or truck
  - CLIP says the road is wet
- This photo is one row in the table behind all our analysis.
- *(can cut)* The dashboard doesn't run any model when it opens; it only reads the tables the pipeline already built, so it loads fast.
- 👉 *switch back to slide 19*

---

## 8 · Kongpob — wrap-up (14:00–14:40)

### Slide 19 · So what? (about 20 seconds)
- In short: rain doesn't add cars, but it makes a third of the motorbikes disappear within minutes.
- People really do feel the rush hour, but where they complain is where the people are, not where traffic is worst.
- If the city only looks at complaints, it may fix the wrong junction. Camera data can fill in that gap.

### Slide 20 · Limits and next steps (about 20 seconds)
- Limits
  - Only one week of data, with just two weekend days.
  - The vehicle counts are a lower bound: by day the model finds about 65 percent of all the vehicles a person counts.
  - The hand labels were made by a single person.
- If we carried on, we'd fine-tune the model on Bangkok photos and collect data across a whole rainy season.

---

## 9 · Everyone — close (14:40–14:50)

### Slide 21 · Thank you
- Thanks for watching. All the code, slides and notebooks are in our group's Google Drive.

---

## After recording

1. Check the total length: it must be **15:00 or less**.
2. Upload to YouTube as **Unlisted** or Public.
3. Open the link in an **incognito** window: it must play without logging in.
4. Put the link in `docs/team/submission_checklist.md` and in the Drive folder's README.
