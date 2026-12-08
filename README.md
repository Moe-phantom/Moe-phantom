# Mohamed Alwathiq

Mechatronics Engineering student at **Universiti Teknologi Malaysia**, working on **applied AI for high-stakes systems**, where a wrong answer has a cost and the model has to explain itself.

**Research interests:** LLM reasoning and test-time compute · agentic systems · industrial fault diagnosis · clinical decision support

---

### 📄 Publication

**Test-Time Compute and Semantic Safety Filtering for Industrial Fault Attribution**
*Accepted at IEEE IRAI 2026* · with Moaz Jalal

An LLM diagnostic pipeline for industrial machinery. It reasons over several fault hypotheses before answering, then passes every recommendation through a safety shield. On a cross-severity benchmark built from the CWRU bearing dataset:

- Classical baselines (SVM, Random Forest, KNN) fall to **11–26% inner-race recall** when tested on advanced faults after training on early ones
- Test-time compute with self-consistency (Llama-3.1-8B) reaches **84.7% accuracy**, 17.4 points above Random Forest
- A sentence-transformer safety shield blocks **93.3%** of adversarial unsafe recommendations (regex filtering blocks 16.7%), with a 0.4% false-positive rate

[Code](https://github.com/Moe-phantom/TTC-and-Semantic-Safety-Filtering-for-Industrial-Fault-Attribution)

---

### 🔬 Selected projects

| Project | What it is |
|---|---|
| [**ExoDetect AI**](https://github.com/Moe-phantom/Beyondinfinity) | Exoplanet classifier for Kepler, K2 and TESS (NASA Space Apps 2025). XGBoost/LightGBM running in the browser, archive lookup, batch CSV and a BLS light-curve search. [Live site](https://moe-phantom.github.io/Beyondinfinity/) |
| [**LabLens**](https://github.com/Moe-phantom/LabLens) | Private, offline microbiology assistant that runs on a laptop. OpenCV colony counting, a YOLOv11-Nano contamination detector trained on AGAR, and Llama 3.2 (via Ollama) writing the lab report. No cloud, no GPU. |
| [**Medical agentic RAG**](https://github.com/Moe-phantom/Medical_AI_agent) | Maker–checker–refiner RAG pipeline for medical questions, with ChromaDB retrieval, source reliability scores and safety checks before an answer is returned. |
| [**Neuro-symbolic fact checker**](https://github.com/Moe-phantom/NEURO_SYMBOLIC_AI) | Checks claims against live web evidence. A dual DistilBERT encoder with cross-attention between claim and retrieved evidence, trained on LIAR2 (AIROST UTM internship). |
| [**finance-eval**](https://github.com/Moe-phantom/finance-eval) | Evaluation harness for financial ML. Catches common leakage bugs, runs embargoed chronological splits, and judges results only against the strongest baseline. |
| [**Multilingual health QA**](https://github.com/Moe-phantom/Zindi-Multilingual-Health-QA) | Zindi competition. Routes each question to TF-IDF retrieval or a QLoRA-tuned Qwen2.5-7B, depending on how often answers repeat in that language subset. |
| [**Dry spell prediction**](https://github.com/Moe-phantom/IndabaX-hackathon-) | IndabaX Sudan hackathon, **7th of 68**. Drought early warning with XGBoost under heavy class imbalance and distribution shift. |
| [**ARC agent**](https://github.com/Moe-phantom/Arc-Agent) | *In progress.* A coding agent that fixes failing tests, evaluated on SWE-bench Verified instances in Docker. |

---

### 🛠️ Tools I use

**ML:** Python · PyTorch · Hugging Face Transformers · PEFT/LoRA · TRL (SFT, DPO) · scikit-learn · XGBoost · LightGBM
**LLM systems:** Llama · Qwen · Ollama · ChromaDB · sentence-transformers · RAG and agent pipelines
**Vision & robotics:** OpenCV · YOLO · ROS 2 · MoveIt · Gazebo

---

### 📫 Contact

[LinkedIn](https://www.linkedin.com/in/mohamed-alwathiq) · [alwathiqali@graduate.utm.my](mailto:alwathiqali@graduate.utm.my)
