# 🐦 Birdly: AI-Powered Bird Sound Recognition Assistant
Birdly is an intelligent, multi-turn bird sound recognition assistant designed to resolve acoustic ambiguities. Traditional bird monitoring systems rely purely on audio data, which can be easily corrupted by environmental noise or microphone defects. Birdly drastically optimizes the accuracy of species identification by cross-referencing acoustic data with real-time, localized, and seasonal occurrences.

---

## 🔍 What it does
Birdly provides a geographically calibrated bird sound identification platform. When a user uploads an audio recording, Birdly executes a chained tool-workflow: it uses acoustic analysis to extract candidate species, queries the regional Swedish species observation framework (Artportalen) for recent real-world sightings within the area, and fuses these signals together. 

## 🏗️ Multi-Agent Architecture
We engineered Birdly using a decoupled multi-agent architecture composed of a **Planner Mode** and a **Writer Mode**. The Planner acts as the orchestrator—analyzing message history, extracting attachments, setting fallback spatial parameters (defaulting to Sweden), and designing a sequential plan of execution. The Writer serves as the interface layer, synthesizing complex tool execution logs into clean, human-readable markdown formats.

### 🧮 The Core Algorithm
To resolve acoustic ambiguities, we implemented a custom scoring mechanism that combines acoustic confidence with regional observation density using logarithmic smoothing:

$$
S_{final} = w_1 \cdot S_{audio} + w_2 \cdot S_{geo}
$$

- **Audio Score ($S_{audio}$)**: This is the raw acoustic confidence score provided by the BirdNET analysis tool. It represents how strongly the neural network believes the uploaded audio matches the acoustic signature of a specific bird species.

- **Geo Score ($S_{geo}$)**: This acts as our geographic and seasonal reality check. We query the Artportalen API to retrieve the total number of verified sightings for each candidate species within the specific target area over the past 30 days.

- **Logarithmic Normalization for Geo Score ($S_{geo}$)**: Because real-world sighting counts can range from zero to tens of thousands, we cannot simply add raw counts to the audio probability. Instead, we apply a logarithmic scaling method to the sighting counts. This compresses the massive disparities in raw data and smoothly normalizes the geographic evidence into a standard 0 to 1 probability scale.

- **The Final Fusion**: By calculating a weighted average of these two normalized scores ($S_{audio}$ and $S_{geo}$), the algorithm dynamically corrects the final leaderboard. It effectively down-ranks acoustic anomalies (e.g., a bird that sounds similar but isn't native to the area) and confidently promotes species that are biologically verified to be thriving in that specific region right now.

## 🏆 Accomplishments that I am proud of
- **Defensive Intercept Architecture**: Built an elegant "Early Return" validation mechanism that halts data-fetching pipelines gracefully if no matching taxonomical IDs are resolved.
- **Flawless Score Fusion Proof of Concept**: Successfully demonstrated a live data correction where a bird species originally ranked second by audio alone was promoted to number one due to over 11,000 localized observations.
- **Resilient Stream Trimming**: Implemented a robust parsing engine that safely isolates clean JSON payloads by anchoring on structural bracket boundaries, completely neutralizing extraneous Chain-of-Thought logs or token leaks.

---

## 🛠️ Tech Stack
- **Frontend User Interface**: [Chainlit](https://docs.chainlit.io/)
- **Acoustic Analysis Model**: [BirdNET-Analyzer](https://github.com/kahst/BirdNET-Analyzer)
- **Large Language Model Engine**: DeepSeek-V3 / DeepSeek-R1
- **Biological Framework Databases**: [Artportalen / Dyntaxa APIs](https://www.artportalen.se/) 

---

## 🚀 Local Setup & Installation Guide

Follow these steps to run Birdly locally on your system.

### 1. Clone the Repository
Clone the project code using your custom link and enter the project directory:

```bash
git clone [https://github.com/your-username/birdly.git](https://github.com/your-username/birdly.git)
cd birdly
```

### 2. Configure the Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate.fish 
# On Mac use: source .venv/bin/activate  # On Windows use: .venv\\Scripts\\activate
```

### 3. Install all the required dependencies:
```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables (⚠️ Required)
Birdly requires access to the DeepSeek API and the Swedish ArtDatabanken API. Create a file named .env in the root directory of the project and supply your credentials
```bash
# Supply your DeepSeek API Key
DEEPSEEK_API_KEY="your_deepseek_api_key_here"

# Supply your Artportalen / Dyntaxa API Keys
ARTPORTALEN_API_KEY="your_artportalen_api_key_here"
Taxon_API_KEY="your_taxon_api_key_here"
```

### 5. Run the Application
Because Birdly seamlessly integrates the core AI agent logic directly into the Chainlit application, you only need **one single terminal** to launch the entire platform and monitor the background reasoning process.

Activate your virtual environment and execute the following command:

```bash
chainlit run chainlit_app.py -w --port 8001
```
