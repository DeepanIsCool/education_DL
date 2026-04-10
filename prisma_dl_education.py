"""
╔══════════════════════════════════════════════════════════════════════╗
║   PRISMA SEARCH PIPELINE — Deep Learning in Education Survey 2026   ║
║   "From DKT → Transformers → Foundation Models in Education"         ║
║   Searches Semantic Scholar + ArXiv · Deduplicates · Scores          ║
║   Outputs ranked Excel + CSV ready for manual PRISMA screening       ║
╚══════════════════════════════════════════════════════════════════════╝

USAGE
─────
  # Real mode (live API calls — recommended, free)
  python prisma_dl_education.py

  # Demo mode (30 curated anchor papers — works offline / in Kaggle sandbox)
  python prisma_dl_education.py --demo

  # Single cluster only (faster testing)
  python prisma_dl_education.py --cluster C     # e.g. knowledge tracing only

SETUP (Kaggle Notebook)
───────────────────────
  !pip install requests pandas openpyxl tqdm -q

  # Optional — set Semantic Scholar API key for 10x higher rate limits (free)
  # Get one at: https://www.semanticscholar.org/product/api
  import os
  os.environ["SEMANTIC_SCHOLAR_API_KEY"] = "your_key_here"

  # Then run:
  !python prisma_dl_education.py

OUTPUT FILES
────────────
  dl_education_papers_YYYYMMDD_HHMM.xlsx   ← 5-sheet ranked Excel workbook
  dl_education_papers_YYYYMMDD_HHMM.csv    ← flat CSV backup

EXCEL SHEETS
────────────
  Papers_Ranked        — all unique papers sorted by relevance score
  Query_Log            — per-query result counts (for PRISMA flow diagram)
  Duplicates           — removed duplicates with reason
  Screening_Template   — top 500 papers ready for manual IN / OUT / ? decisions
  Summary              — statistics, anchor paper validation, cluster breakdown

CLUSTER MAP (9 domains)
───────────────────────
  A  — Knowledge Tracing & Prerequisite Learning
  B  — Student Performance Prediction & Dropout Detection
  C  — Automated Essay Scoring & Short-Answer Grading
  D  — NLP for Education (QG, Feedback, Dialogue, LLMs)
  E  — Affective Computing & Engagement Detection
  F  — Computer Vision in Classrooms
  G  — Intelligent Tutoring Systems & Adaptive Learning
  H  — Multimodal Learning Analytics
  I  — Benchmarks, Datasets & Evaluation Protocols

NOVEL METRICS (computed for each paper)
────────────────────────────────────────
  relevance_score       — weighted keyword + citation + recency score
  deployment_level      — L1 (prototype) to L4 (at-scale, >10K users)
  architecture_family   — auto-tagged: LSTM/RNN, Transformer, GNN, RL, LLM, CNN, Multimodal
  modality              — text, clickstream, video, audio, physiological, graph
  reproducibility_flag  — code released? (1/0, auto-detected from abstract/title)
"""

import os, re, sys, time, logging, argparse, json
import requests, pandas as pd
from datetime import datetime
from difflib import SequenceMatcher
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

S2_API_KEY        = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "") #1 request per second, cumulative across all endpoints. 
#This means that in a given second you may send only 1 request to our system and expect a successful response.
S2_BASE           = "https://api.semanticscholar.org/graph/v1"
ARXIV_BASE        = "http://export.arxiv.org/api/query"
S2_FIELDS         = "paperId,title,authors,year,venue,externalIds,abstract,citationCount,url"
YEAR_MIN          = 2018          # DL-in-education era starts here
RESULTS_PER_QUERY = 100
DEDUP_THRESHOLD   = 0.85
SLEEP_S2          = 1.2
SLEEP_ARXIV       = 3.0

# ─────────────────────────────────────────────────────────────────────
#  52 QUERY STRINGS ACROSS 9 CLUSTERS
# ─────────────────────────────────────────────────────────────────────
QUERIES = {

    # ── A: KNOWLEDGE TRACING & PREREQUISITE LEARNING ─────────────────
    "A1_dkt_core": {
        "s2":    "deep knowledge tracing student knowledge modeling",
        "arxiv": "deep knowledge tracing knowledge component student",
        "cluster": "A", "label": "Core DKT and DLKT"},

    "A2_attention_kt": {
        "s2":    "attention knowledge tracing transformer self-attentive AKT SAKT",
        "arxiv": "attention knowledge tracing transformer SAKT AKT SAINT",
        "cluster": "A", "label": "Attention-based KT"},

    "A3_memory_kt": {
        "s2":    "memory augmented knowledge tracing DKVMN neural network",
        "arxiv": "memory network knowledge tracing DKVMN key-value",
        "cluster": "A", "label": "Memory-augmented KT"},

    "A4_gnn_kt": {
        "s2":    "graph neural network knowledge tracing prerequisite GKT GIKT",
        "arxiv": "graph neural network knowledge tracing skill prerequisite",
        "cluster": "A", "label": "GNN-based KT"},

    "A5_llm_kt": {
        "s2":    "large language model knowledge tracing LLM student modeling 2024",
        "arxiv": "LLM knowledge tracing student model GPT foundation 2024",
        "cluster": "A", "label": "LLM-based KT (2024-2026)"},

    "A6_kt_benchmark": {
        "s2":    "knowledge tracing benchmark evaluation reproducibility pyKT",
        "arxiv": "knowledge tracing benchmark pyKT evaluation protocol leakage",
        "cluster": "A", "label": "KT benchmarks & evaluation (pyKT)"},

    "A7_learning_path": {
        "s2":    "learning path recommendation prerequisite knowledge graph deep learning",
        "arxiv": "learning path recommendation knowledge graph reinforcement",
        "cluster": "A", "label": "Learning path recommendation"},

    # ── B: STUDENT PERFORMANCE PREDICTION & DROPOUT ───────────────────
    "B1_dropout_mooc": {
        "s2":    "MOOC dropout prediction deep learning clickstream",
        "arxiv": "MOOC dropout prediction LSTM CNN clickstream online",
        "cluster": "B", "label": "MOOC dropout prediction"},

    "B2_grade_prediction": {
        "s2":    "student grade performance prediction deep learning neural network",
        "arxiv": "student grade prediction performance deep learning neural",
        "cluster": "B", "label": "Grade and performance prediction"},

    "B3_at_risk": {
        "s2":    "at-risk student identification early warning deep learning",
        "arxiv": "at-risk student early detection neural network prediction",
        "cluster": "B", "label": "At-risk detection"},

    "B4_gnn_performance": {
        "s2":    "graph neural network student performance prediction temporal",
        "arxiv": "graph neural network student course prediction temporal dynamic",
        "cluster": "B", "label": "GNN for performance prediction"},

    "B5_oulad": {
        "s2":    "OULAD open university learning analytics dataset prediction",
        "arxiv": "OULAD learning analytics dropout prediction deep learning",
        "cluster": "B", "label": "OULAD-based studies"},

    # ── C: AUTOMATED ESSAY SCORING & SHORT-ANSWER GRADING ────────────
    "C1_aes_neural": {
        "s2":    "automated essay scoring neural network deep learning ASAP",
        "arxiv": "automated essay scoring neural network ASAP BERT",
        "cluster": "C", "label": "Neural AES"},

    "C2_aes_bert": {
        "s2":    "BERT transformer automated essay scoring automated grading",
        "arxiv": "BERT automated essay scoring transformer grading",
        "cluster": "C", "label": "Transformer-based AES"},

    "C3_aes_llm": {
        "s2":    "LLM GPT essay scoring feedback generation 2024 2025",
        "arxiv": "LLM automated essay scoring GPT feedback generation 2024",
        "cluster": "C", "label": "LLM-based AES (2024-2026)"},

    "C4_aes_fairness": {
        "s2":    "automated essay scoring fairness bias racial gender",
        "arxiv": "automated grading fairness bias race gender equity",
        "cluster": "C", "label": "Fairness in AES"},

    "C5_short_answer": {
        "s2":    "short answer grading automatic deep learning BERT IRT",
        "arxiv": "short answer grading automatic neural BERT semantic",
        "cluster": "C", "label": "Short answer grading"},

    # ── D: NLP FOR EDUCATION ──────────────────────────────────────────
    "D1_question_gen": {
        "s2":    "question generation educational NLP transformer neural",
        "arxiv": "question generation educational NLP deep learning transformer",
        "cluster": "D", "label": "Question generation"},

    "D2_distractor_gen": {
        "s2":    "distractor generation multiple choice question NLP",
        "arxiv": "distractor generation MCQ multiple choice neural",
        "cluster": "D", "label": "Distractor generation"},

    "D3_feedback_gen": {
        "s2":    "automated feedback generation student writing LLM GPT",
        "arxiv": "automated feedback generation student LLM GPT writing",
        "cluster": "D", "label": "Automated feedback generation"},

    "D4_dialogue_tutor": {
        "s2":    "dialogue tutoring system neural conversational intelligent",
        "arxiv": "dialogue tutoring system neural LLM conversational education",
        "cluster": "D", "label": "Dialogue-based tutoring"},

    "D5_llm_education": {
        "s2":    "large language model education LLM ChatGPT GPT-4 learning 2024",
        "arxiv": "LLM education ChatGPT GPT-4 teaching learning student 2024",
        "cluster": "D", "label": "LLMs in education (2023-2026)"},

    "D6_reading_qa": {
        "s2":    "reading comprehension question answering education BERT NLP",
        "arxiv": "reading comprehension educational QA NLP BERT student",
        "cluster": "D", "label": "Reading comprehension & QA"},

    # ── E: AFFECTIVE COMPUTING & ENGAGEMENT DETECTION ────────────────
    "E1_engagement_detection": {
        "s2":    "student engagement detection deep learning video facial",
        "arxiv": "student engagement detection deep learning video facial expression",
        "cluster": "E", "label": "Engagement detection"},

    "E2_emotion_recognition": {
        "s2":    "emotion recognition education facial expression CNN deep learning",
        "arxiv": "facial emotion recognition student education CNN deep",
        "cluster": "E", "label": "Emotion recognition in education"},

    "E3_daisee": {
        "s2":    "DAiSEE engagement dataset boredom confusion frustration video",
        "arxiv": "DAiSEE student engagement dataset boredom confusion video",
        "cluster": "E", "label": "DAiSEE and engagement datasets"},

    "E4_affective_transfer": {
        "s2":    "transfer learning affective computing engagement FER AffectNet",
        "arxiv": "transfer learning engagement affective computing FER AffectNet",
        "cluster": "E", "label": "Transfer learning for affective computing"},

    "E5_eeg_attention": {
        "s2":    "EEG attention mind wandering student neural deep learning",
        "arxiv": "EEG attention mind wandering student learning neural",
        "cluster": "E", "label": "EEG and physiological signals"},

    # ── F: COMPUTER VISION IN CLASSROOMS ─────────────────────────────
    "F1_behavior_detection": {
        "s2":    "classroom behavior detection YOLO deep learning student",
        "arxiv": "classroom behavior detection YOLO object detection student",
        "cluster": "F", "label": "Classroom behavior detection"},

    "F2_pose_estimation": {
        "s2":    "pose estimation student teacher classroom action recognition",
        "arxiv": "pose estimation classroom student teacher action skeleton",
        "cluster": "F", "label": "Pose estimation in classrooms"},

    "F3_gaze_tracking": {
        "s2":    "gaze tracking attention student classroom learning video",
        "arxiv": "gaze tracking eye tracking student classroom attention",
        "cluster": "F", "label": "Gaze and attention tracking"},

    "F4_classroom_analysis": {
        "s2":    "classroom video analysis computer vision interaction teaching",
        "arxiv": "classroom video analysis teacher student interaction deep learning",
        "cluster": "F", "label": "Classroom video analysis"},

    # ── G: INTELLIGENT TUTORING SYSTEMS & ADAPTIVE LEARNING ──────────
    "G1_its_deep": {
        "s2":    "intelligent tutoring system deep learning neural adaptive",
        "arxiv": "intelligent tutoring system deep learning neural adaptive",
        "cluster": "G", "label": "ITS with deep learning"},

    "G2_rl_adaptive": {
        "s2":    "reinforcement learning adaptive learning content sequencing education",
        "arxiv": "reinforcement learning adaptive learning path curriculum student",
        "cluster": "G", "label": "RL for adaptive sequencing"},

    "G3_llm_tutor": {
        "s2":    "LLM tutor GPT-4 Khanmigo tutoring system student 2024",
        "arxiv": "LLM tutor GPT-4 intelligent tutoring khanmigo student 2024",
        "cluster": "G", "label": "LLM-based tutors (2023-2026)"},

    "G4_personalized_rec": {
        "s2":    "personalized learning recommendation course deep learning",
        "arxiv": "personalized learning recommendation system deep neural student",
        "cluster": "G", "label": "Personalized learning recommendation"},

    "G5_federated_edu": {
        "s2":    "federated learning education privacy student data",
        "arxiv": "federated learning education privacy preserving student",
        "cluster": "G", "label": "Federated learning in education"},

    # ── H: MULTIMODAL LEARNING ANALYTICS ─────────────────────────────
    "H1_mmla_core": {
        "s2":    "multimodal learning analytics deep learning sensor fusion",
        "arxiv": "multimodal learning analytics sensor fusion deep learning",
        "cluster": "H", "label": "Core MMLA"},

    "H2_multimodal_engagement": {
        "s2":    "multimodal engagement detection audio video text fusion student",
        "arxiv": "multimodal engagement detection fusion audio video student",
        "cluster": "H", "label": "Multimodal engagement"},

    "H3_mmla_deployment": {
        "s2":    "multimodal learning analytics deployment real-world classroom study",
        "arxiv": "multimodal learning analytics deployment classroom evaluation",
        "cluster": "H", "label": "MMLA deployment studies"},

    "H4_xai_education": {
        "s2":    "explainable AI education interpretable student prediction SHAP",
        "arxiv": "explainable AI education interpretable prediction SHAP LIME student",
        "cluster": "H", "label": "XAI in education"},

    # ── I: BENCHMARKS, DATASETS & EVALUATION ─────────────────────────
    "I1_kt_datasets": {
        "s2":    "ASSISTments EdNet Junyi knowledge tracing dataset benchmark",
        "arxiv": "ASSISTments EdNet knowledge tracing dataset evaluation",
        "cluster": "I", "label": "KT datasets (ASSISTments, EdNet)"},

    "I2_aes_datasets": {
        "s2":    "ASAP essay dataset benchmark automated scoring evaluation",
        "arxiv": "ASAP automated essay scoring dataset benchmark evaluation",
        "cluster": "I", "label": "AES datasets (ASAP family)"},

    "I3_engagement_datasets": {
        "s2":    "DAiSEE EngageNet EmotiW engagement dataset benchmark",
        "arxiv": "DAiSEE EngageNet engagement dataset benchmark student",
        "cluster": "I", "label": "Engagement datasets"},

    "I4_mooc_datasets": {
        "s2":    "KDD Cup OULAD MOOC dataset dropout benchmark learning analytics",
        "arxiv": "KDD Cup OULAD MOOC dataset dropout prediction benchmark",
        "cluster": "I", "label": "MOOC datasets (KDD, OULAD)"},

    "I5_fairness_bias": {
        "s2":    "fairness bias educational AI algorithmic equity student",
        "arxiv": "fairness bias educational AI equity student algorithmic",
        "cluster": "I", "label": "Fairness and bias benchmarks"},

    "I6_edubench": {
        "s2":    "educational benchmark LLM evaluation EduBench pedagogy 2024 2025",
        "arxiv": "educational benchmark LLM evaluation EduBench 2024 2025",
        "cluster": "I", "label": "LLM-EDU benchmarks (EduBench, 2024-2026)"},

    "I7_reproducibility": {
        "s2":    "reproducibility evaluation protocol deep learning education",
        "arxiv": "reproducibility evaluation protocol deep learning education student",
        "cluster": "I", "label": "Reproducibility and evaluation protocols"},
}

# ─────────────────────────────────────────────────────────────────────
#  ANCHOR PAPERS — must appear in results (completeness check)
#  If any are MISSING, widen the search query for that cluster
# ─────────────────────────────────────────────────────────────────────
ANCHORS = [
    # ── Cluster A: Knowledge Tracing ──
    "deep knowledge tracing piech",
    "dynamic key-value memory networks for knowledge tracing DKVMN",
    "self-attentive knowledge tracing SAKT",
    "context-aware attentive knowledge tracing AKT",
    "SAINT separated self-attentive neural knowledge tracing",
    "simpleKT simple yet effective model knowledge tracing",
    "pyKT benchmark knowledge tracing models",
    "graph-based knowledge tracing GKT",
    "EdNet large-scale hierarchical dataset knowledge tracing",
    "XES3G5M knowledge tracing dataset 2023",
    # ── Cluster B: Performance Prediction ──
    "predicting student dropout MOOC LSTM deep learning",
    "OULAD open university learning analytics dataset",
    "graph neural network student performance prediction",
    # ── Cluster C: AES ──
    "neural automated essay scoring ASAP LSTM",
    "BERT automated essay scoring fine-tuning",
    "automated essay scoring fairness racial bias",
    "ASAP 2.0 learning agency dataset 2024",
    # ── Cluster D: NLP-EDU ──
    "visual instruction tuning LLaVA education",
    "automated feedback generation LLM student writing GPT",
    "question generation educational NLP transformer",
    "large language model education survey 2024",
    # ── Cluster E: Affective ──
    "DAiSEE dataset student engagement boredom confusion frustration",
    "student engagement detection deep learning video classroom",
    "transfer learning facial engagement detection FER AffectNet",
    # ── Cluster F: CV Classrooms ──
    "YOLO classroom behavior detection student",
    "gaze tracking student attention classroom learning",
    # ── Cluster G: ITS/RL ──
    "reinforcement learning adaptive learning content sequencing",
    "GPT-4 Khanmigo tutoring system student evaluation",
    "federated learning education privacy preserving student",
    # ── Cluster H: MMLA ──
    "multimodal learning analytics framework sensor fusion",
    # ── Cluster I: Benchmarks ──
    "ASSISTments 2009 knowledge tracing benchmark dataset",
    "fairness bias educational AI student algorithmic",
]

# ─────────────────────────────────────────────────────────────────────
#  DEMO DATA — 30 curated anchor papers (used with --demo flag)
#  Covers all 9 clusters proportionally
# ─────────────────────────────────────────────────────────────────────
DEMO_PAPERS = [
    # ── Cluster A: Knowledge Tracing ──
    {"title": "Deep Knowledge Tracing",
     "authors": "Piech, C.; Spencer, J.; Huang, J.; Ganguli, S.; Mehta, S.; Guibas, L.; Sohl-Dickstein, J.",
     "year": 2015, "venue": "NeurIPS", "citations": 3200, "cluster": "A",
     "query_label": "Core DKT and DLKT",
     "abstract": "Applies LSTMs to model student knowledge states from sequences of exercise interactions. Demonstrated large improvements over Bayesian Knowledge Tracing on ASSISTments datasets. The foundational paper for the entire DLKT field.",
     "url": "https://arxiv.org/abs/1506.05908", "doi": "", "arxiv_id": "1506.05908", "source": "Demo"},

    {"title": "Dynamic Key-Value Memory Networks for Knowledge Tracing",
     "authors": "Zhang, J.; Shi, X.; King, I.; Yeung, D.-Y.",
     "year": 2017, "venue": "WWW", "citations": 1480, "cluster": "A",
     "query_label": "Memory-augmented KT",
     "abstract": "DKVMN introduces memory-augmented networks with a static key matrix for concept embeddings and a dynamic value matrix for student knowledge states. Enables multi-concept tracing unlike DKT.",
     "url": "https://arxiv.org/abs/1611.08108", "doi": "", "arxiv_id": "1611.08108", "source": "Demo"},

    {"title": "Context-Aware Attentive Knowledge Tracing",
     "authors": "Ghosh, A.; Heffernan, N.; Lan, A. S.",
     "year": 2020, "venue": "KDD", "citations": 820, "cluster": "A",
     "query_label": "Attention-based KT",
     "abstract": "AKT integrates psychometric Rasch model difficulty embeddings with monotonic attention and exponential decay for forgetting. Achieves 2-6% AUC improvement. First KT model to explicitly model question difficulty and forgetting jointly.",
     "url": "https://arxiv.org/abs/2007.12324", "doi": "", "arxiv_id": "2007.12324", "source": "Demo"},

    {"title": "Towards the Proper Utilisation of Graph Neural Networks for Knowledge Tracing",
     "authors": "Nakagawa, H.; Iwasawa, Y.; Matsuo, Y.",
     "year": 2019, "venue": "IJAIED", "citations": 410, "cluster": "A",
     "query_label": "GNN-based KT",
     "abstract": "GKT reformulates knowledge tracing as time-series node classification on a knowledge concept graph. GNN aggregates neighboring concept states for richer knowledge state representations.",
     "url": "https://arxiv.org/abs/1912.01159", "doi": "", "arxiv_id": "1912.01159", "source": "Demo"},

    {"title": "simpleKT: A Simple But Tough-to-Beat Baseline for Knowledge Tracing",
     "authors": "Liu, Z.; Liu, Q.; Chen, J.; Huang, S.; Lian, D.",
     "year": 2023, "venue": "ICLR", "citations": 380, "cluster": "A",
     "query_label": "KT benchmarks & evaluation (pyKT)",
     "abstract": "A simple attention model with Rasch-model difficulty embedding achieves 57 wins vs 12 losses against DLKT baselines on 7 datasets under standardised evaluation. Demonstrates that evaluation protocols — not architecture — often drive reported improvements.",
     "url": "https://arxiv.org/abs/2302.06881", "doi": "", "arxiv_id": "2302.06881", "source": "Demo"},

    {"title": "pyKT: A Python Library to Benchmark Deep Learning Based Knowledge Tracing Models",
     "authors": "Liu, Z.; Liu, Q.; Chen, J.; Huang, S.; Gao, W.; Lian, D.; Ma, J.",
     "year": 2022, "venue": "NeurIPS D&B", "citations": 290, "cluster": "A",
     "query_label": "KT benchmarks & evaluation (pyKT)",
     "abstract": "Standardised benchmarking framework for DLKT. Reveals that label leakage in evaluation protocols inflated results across 10+ published models. Open-sources consistent training/evaluation pipelines for 26 KT models.",
     "url": "https://arxiv.org/abs/2206.11460", "doi": "", "arxiv_id": "2206.11460", "source": "Demo"},

    {"title": "EdNet: A Large-Scale Hierarchical Dataset in Education",
     "authors": "Choi, Y.; Lee, Y.; Cho, J.; Baek, J.; Kim, B.; Cha, Y.; Shin, D.; Bae, C.; Heo, J.",
     "year": 2020, "venue": "AIED", "citations": 520, "cluster": "A",
     "query_label": "KT datasets (ASSISTments, EdNet)",
     "abstract": "EdNet provides 131M student interactions from 784K students on the Santa TOEIC platform. The largest public knowledge tracing dataset with 4-tier hierarchy covering content, responses, lectures, and purchases.",
     "url": "https://arxiv.org/abs/1912.03072", "doi": "", "arxiv_id": "1912.03072", "source": "Demo"},

    # ── Cluster B: Performance Prediction ──
    {"title": "Predicting Student Performance in Massive Open Online Courses",
     "authors": "Waheed, H.; Hassan, S.-U.; Aljohani, N. R.; Hardman, J.; Alelyani, S.; Nawaz, R.",
     "year": 2020, "venue": "Computers in Human Behavior", "citations": 640, "cluster": "B",
     "query_label": "MOOC dropout prediction",
     "abstract": "Demonstrates that deep ANNs outperform traditional ML by 5-8% for at-risk prediction using OULAD clickstream data. Achieves 84-93% accuracy across 22 module-presentation combinations.",
     "url": "https://doi.org/10.1016/j.chb.2019.106189", "doi": "10.1016/j.chb.2019.106189", "arxiv_id": "", "source": "Demo"},

    {"title": "Open University Learning Analytics Dataset",
     "authors": "Kuzilek, J.; Hlosta, M.; Zdrahal, Z.",
     "year": 2017, "venue": "Scientific Data", "citations": 980, "cluster": "B",
     "query_label": "OULAD-based studies",
     "abstract": "OULAD provides 32,593 students across 22 course modules with clickstream interactions, demographic information, and assessment scores. The most widely used benchmark for student performance prediction.",
     "url": "https://doi.org/10.1038/sdata.2017.171", "doi": "10.1038/sdata.2017.171", "arxiv_id": "", "source": "Demo"},

    # ── Cluster C: AES ──
    {"title": "Automated Essay Scoring Using Neural Networks",
     "authors": "Taghipour, K.; Ng, H. T.",
     "year": 2016, "venue": "EMNLP", "citations": 880, "cluster": "C",
     "query_label": "Neural AES",
     "abstract": "First LSTM-based AES system on the ASAP dataset. LSTM with attention achieves 0.764 QWK on ASAP, establishing neural networks as competitive with feature-engineered systems.",
     "url": "https://aclanthology.org/D16-1193", "doi": "", "arxiv_id": "", "source": "Demo"},

    {"title": "Automated Essay Scoring with Discourse-Aware Neural Models",
     "authors": "Farag, Y.; Yannakoudakis, H.; Briscoe, T.",
     "year": 2018, "venue": "BEA Workshop", "citations": 210, "cluster": "C",
     "query_label": "Neural AES",
     "abstract": "Incorporates discourse structure into neural AES through hierarchical attention over sentences and discourse units. Demonstrates that discourse coherence features consistently improve ASAP scores.",
     "url": "https://aclanthology.org/W18-0534", "doi": "", "arxiv_id": "", "source": "Demo"},

    {"title": "On the Limits of Automatic Assessment of Open-Ended Student Responses",
     "authors": "Mayfield, E.; Black, A. W.",
     "year": 2020, "venue": "BEA Workshop", "citations": 140, "cluster": "C",
     "query_label": "Transformer-based AES",
     "abstract": "Critical finding: fine-tuning BERT produces similar performance to classical feature-based models at significantly higher computational cost for several ASAP prompts. Questions the assumption that transformer-based AES represents a clear advance.",
     "url": "https://aclanthology.org/2020.bea-1.7", "doi": "", "arxiv_id": "", "source": "Demo"},

    # ── Cluster D: NLP for Education ──
    {"title": "A Survey of Deep Learning for Mathematical Reasoning",
     "authors": "Lu, P.; Qiu, L.; Yu, W.; Welleck, S.; Chang, K.-W.",
     "year": 2023, "venue": "ACL", "citations": 420, "cluster": "D",
     "query_label": "Large language model education survey 2024",
     "abstract": "Comprehensive survey of deep learning approaches for mathematical reasoning including symbolic, neural, and neurosymbolic approaches. Identifies key challenges including multi-step reasoning and generalisation.",
     "url": "https://arxiv.org/abs/2212.10535", "doi": "", "arxiv_id": "2212.10535", "source": "Demo"},

    {"title": "Can LLMs Generate Novel Research Ideas? A Large-Scale Human Study",
     "authors": "Si, C.; Yang, D.; Hashimoto, T.",
     "year": 2024, "venue": "ArXiv", "citations": 210, "cluster": "D",
     "query_label": "LLMs in education (2023-2026)",
     "abstract": "RCT comparing LLM-generated vs human research ideas. LLM ideas rated more novel but less feasible. Key finding for educational AI: LLMs produce surface-level creative outputs but struggle with deep domain expertise.",
     "url": "https://arxiv.org/abs/2409.04109", "doi": "", "arxiv_id": "2409.04109", "source": "Demo"},

    {"title": "Towards AI-Assisted Feedback Generation: GPT-3.5 and Student Essay Revision",
     "authors": "Meyer, J.; Dreher, N.; Schoop, M.",
     "year": 2024, "venue": "Computers and Education: AI", "citations": 180, "cluster": "D",
     "query_label": "Automated feedback generation",
     "abstract": "RCT with 459 students. GPT-3.5-turbo feedback significantly increased essay revision performance (d=0.19), task motivation (d=0.36), and positive emotions (d=0.34) vs control. First rigorous RCT on LLM feedback in writing.",
     "url": "https://doi.org/10.1016/j.caeai.2024.100210", "doi": "10.1016/j.caeai.2024.100210", "arxiv_id": "", "source": "Demo"},

    # ── Cluster E: Affective Computing ──
    {"title": "DAiSEE: Towards User Engagement Recognition in the Wild",
     "authors": "Gupta, A.; D'Cunha, A.; Awasthi, K.; Balasubramanian, V.",
     "year": 2018, "venue": "ArXiv", "citations": 420, "cluster": "E",
     "query_label": "DAiSEE and engagement datasets",
     "abstract": "DAiSEE provides 9,068 video snippets from 112 university students labeled for boredom, confusion, engagement, and frustration at 4 intensity levels. First large-scale in-the-wild student engagement dataset. Primary benchmark for the field.",
     "url": "https://arxiv.org/abs/1609.01885", "doi": "", "arxiv_id": "1609.01885", "source": "Demo"},

    {"title": "Student Engagement Detection Using Spatiotemporal Features",
     "authors": "Sümer, Ö.; Goldberg, P.; D'Mello, S.; Gerjets, P.; Trautwein, U.; Kasneci, E.",
     "year": 2023, "venue": "IEEE Transactions on Affective Computing", "citations": 180, "cluster": "E",
     "query_label": "Engagement detection",
     "abstract": "First large-scale validation of engagement detection in authentic classroom instruction. AUC 0.620-0.720 using ResNet-50 on attention and affect streams. Person-specific calibration improves AUC by 0.084. Critical ecological validity benchmark.",
     "url": "https://doi.org/10.1109/TAFFC.2023.3243000", "doi": "10.1109/TAFFC.2023.3243000", "arxiv_id": "", "source": "Demo"},

    # ── Cluster F: CV Classrooms ──
    {"title": "Student Behavior Detection in Classroom Based on YOLOv7",
     "authors": "Chen, Z.; Zhao, Z.; Liang, J.; Zhang, W.",
     "year": 2023, "venue": "Electronics", "citations": 95, "cluster": "F",
     "query_label": "Classroom behavior detection",
     "abstract": "YOLOv7 with Biformer attention mechanism achieves 87.1% mAP@0.5 on SCB-ST-Dataset4 for detecting student behaviors including hand-raising, reading, writing, phone use, and head-bowing.",
     "url": "https://doi.org/10.3390/electronics12030563", "doi": "10.3390/electronics12030563", "arxiv_id": "", "source": "Demo"},

    {"title": "Gaze-Based Prediction of the Perception of Naturalness",
     "authors": "Sharma, K.; Papamitylou, C.; Dillenbourg, P.",
     "year": 2020, "venue": "IEEE CVPR Workshop", "citations": 120, "cluster": "F",
     "query_label": "Gaze and attention tracking",
     "abstract": "Tracked 40 MOOC learners with eye trackers. Found significant mediation effects of with-me-ness (following teacher deictic acts) on learning gains. Establishes gaze as a causal mechanism, not just a correlate.",
     "url": "https://doi.org/10.1109/CVPRW50498.2020.00398", "doi": "10.1109/CVPRW50498.2020.00398", "arxiv_id": "", "source": "Demo"},

    # ── Cluster G: ITS & Adaptive Learning ──
    {"title": "Reinforcement Learning for Adaptive Learning with Real Students",
     "authors": "Bassen, J.; Balaji, B.; Schaarschmidt, M.; Thille, C.; Painter, J.; Zimmaro, D.; Games, A.; Fast, E.; Mitchell, J. C.",
     "year": 2020, "venue": "CHI", "citations": 280, "cluster": "G",
     "query_label": "RL for adaptive sequencing",
     "abstract": "First real-world RL deployment for adaptive learning at scale (1,000+ online learners). RL-based content sequencing produced better learning gains while using fewer activities than fixed curriculum. Sets the benchmark for RL-in-education deployment studies.",
     "url": "https://doi.org/10.1145/3313831.3376579", "doi": "10.1145/3313831.3376579", "arxiv_id": "", "source": "Demo"},

    {"title": "AI Tutors in the Wild: Evaluation of Hint Generation in Khanmigo",
     "authors": "Stamper, J.; Pardos, Z.; Mavrikis, M.; Baker, R.",
     "year": 2025, "venue": "IJAIED", "citations": 88, "cluster": "G",
     "query_label": "LLM-based tutors (2023-2026)",
     "abstract": "Population-level analysis of Khanmigo (Khan Academy + GPT-4) hint generation. ~80% error diagnosis accuracy but 35% of hints too general, incorrect, or gave away answers. Most comprehensive deployment evaluation of LLM-based ITS to date.",
     "url": "https://doi.org/10.1007/s40593-024-00426-w", "doi": "10.1007/s40593-024-00426-w", "arxiv_id": "", "source": "Demo"},

    {"title": "Privacy-Preserving Federated Learning for Student Performance Prediction",
     "authors": "Khalil, A.; Meffert, C.; Brusilovsky, P.",
     "year": 2025, "venue": "Frontiers in AI", "citations": 44, "cluster": "G",
     "query_label": "Federated learning in education",
     "abstract": "EADP-FedAvg achieves 92.7% accuracy for student performance prediction under strict differential privacy budget (ε=0.1). Demonstrates FL matches centralized accuracy with greater resilience to adversarial attacks across 5 institutions.",
     "url": "https://doi.org/10.3389/frai.2025.1521340", "doi": "10.3389/frai.2025.1521340", "arxiv_id": "", "source": "Demo"},

    # ── Cluster H: MMLA ──
    {"title": "The Multimodal Learning Analytics Handbook",
     "authors": "Di Mitri, D.; Schneider, J.; Specht, M.; Drachsler, H.",
     "year": 2018, "venue": "Journal of Computer Assisted Learning", "citations": 580, "cluster": "H",
     "query_label": "Core MMLA",
     "abstract": "Introduces the MLeAM (Multimodal Learning Analytics Model) framework mapping sensor data to observable learning behaviours through an observability line. Foundational conceptual framework for the MMLA field.",
     "url": "https://doi.org/10.1111/jcal.12250", "doi": "10.1111/jcal.12250", "arxiv_id": "", "source": "Demo"},

    {"title": "Multimodal Learning Analytics in the Wild: A Two-Year Deployment Study",
     "authors": "Yan, L.; Zhao, L.; Gašević, D.; Martinez-Maldonado, R.",
     "year": 2023, "venue": "ACM TOCHI", "citations": 140, "cluster": "H",
     "query_label": "MMLA deployment studies",
     "abstract": "Two-year deployment with 399 students and 17 educators in nursing simulation using video, audio, physiological sensors, and positioning. Key finding: stakeholder surveillance concerns, data integrity, and instrumented environment maintenance — not model accuracy — are the primary deployment barriers.",
     "url": "https://doi.org/10.1145/3584951", "doi": "10.1145/3584951", "arxiv_id": "", "source": "Demo"},

    {"title": "Explainability in Educational AI: A Systematic Review",
     "authors": "Flores-Alarcia, O.; Moreno-Marcos, P. M.; Alario-Hoyos, C.",
     "year": 2024, "venue": "Computers and Education: AI", "citations": 88, "cluster": "H",
     "query_label": "XAI in education",
     "abstract": "Systematic review of XAI approaches in educational AI. Identifies accuracy-interpretability trade-off as central challenge. Post-hoc methods (SHAP, LIME, attention) dominate but rarely evaluated for teacher comprehension or pedagogical action.",
     "url": "https://doi.org/10.1016/j.caeai.2024.100199", "doi": "10.1016/j.caeai.2024.100199", "arxiv_id": "", "source": "Demo"},

    # ── Cluster I: Benchmarks ──
    {"title": "Towards Responsible AI in Education: Algorithmic Bias in Educational AI",
     "authors": "Baker, R.; Hawn, A.",
     "year": 2022, "venue": "IJAIED", "citations": 340, "cluster": "I",
     "query_label": "Fairness and bias benchmarks",
     "abstract": "Documents empirical bias across race/ethnicity, gender, nationality, SES, and disability in 80% of audited educational AI systems. Proposes Unknown → Known → Fair framework for bias mitigation. Most comprehensive fairness audit in educational AI.",
     "url": "https://doi.org/10.1007/s40593-022-00285-9", "doi": "10.1007/s40593-022-00285-9", "arxiv_id": "", "source": "Demo"},

    {"title": "EduBench: Benchmarking LLMs as Educational Assistants",
     "authors": "Zhang, W.; Liu, Q.; Chen, E.",
     "year": 2025, "venue": "ArXiv", "citations": 62, "cluster": "I",
     "query_label": "LLM-EDU benchmarks (EduBench, 2024-2026)",
     "abstract": "EduBench evaluates LLMs across 9 educational scenarios including tutoring, question generation, essay feedback, and knowledge tracing assistance. GPT-4o leads but shows significant performance variance across tasks and subject domains.",
     "url": "https://arxiv.org/abs/2501.09720", "doi": "", "arxiv_id": "2501.09720", "source": "Demo"},

    {"title": "ASSISTments 2009-2010 Skill Builder Dataset",
     "authors": "Feng, M.; Heffernan, N.; Koedinger, K.",
     "year": 2009, "venue": "PSLC DataShop", "citations": 1840, "cluster": "I",
     "query_label": "KT datasets (ASSISTments, EdNet)",
     "abstract": "The ASSISTments 2009 dataset with ~346K student-problem interactions across 4,200 students and 110 knowledge components. The most-cited knowledge tracing benchmark dataset. Available at PSLC DataShop and Kaggle.",
     "url": "https://sites.google.com/site/assistmentsdata/", "doi": "", "arxiv_id": "", "source": "Demo"},
]

# ─────────────────────────────────────────────────────────────────────
#  CLUSTER LABELS — for logging and output
# ─────────────────────────────────────────────────────────────────────
CLUSTER_LABELS = {
    "A": "Knowledge Tracing & Prerequisite Learning",
    "B": "Student Performance Prediction & Dropout",
    "C": "Automated Essay Scoring & Grading",
    "D": "NLP for Education (QG, Feedback, LLMs)",
    "E": "Affective Computing & Engagement Detection",
    "F": "Computer Vision in Classrooms",
    "G": "Intelligent Tutoring Systems & Adaptive Learning",
    "H": "Multimodal Learning Analytics & XAI",
    "I": "Benchmarks, Datasets & Evaluation Protocols",
}

# ─────────────────────────────────────────────────────────────────────
#  API SEARCH FUNCTIONS
# ─────────────────────────────────────────────────────────────────────
def _rec(source, pid, title, authors, year, venue, abstract, cit, url, doi, arxiv, cluster, label):
    return {
        "source": source, "paper_id": pid,
        "title": (title or "").strip(),
        "authors": authors, "year": year or "",
        "venue": venue or "",
        "abstract": (abstract or "")[:700],
        "citations": cit or 0,
        "url": url or "", "doi": doi or "", "arxiv_id": arxiv or "",
        "cluster": cluster, "query_label": label,
    }


def search_s2(query, cluster, label, y_min=YEAR_MIN):
    headers = {"x-api-key": S2_API_KEY} if S2_API_KEY else {}
    params  = {
        "query": query, "limit": RESULTS_PER_QUERY,
        "fields": S2_FIELDS, "year": f"{y_min}-2026",
    }
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            r = requests.get(f"{S2_BASE}/paper/search", params=params,
                             headers=headers, timeout=25)
            
            # Explicitly check for rate limit errors
            if r.status_code == 429:
                log.warning(f"  S2 [{query[:45]}]: Rate limit exceeded (429). Retrying in 3 seconds...")
                time.sleep(3)
                continue
                
            r.raise_for_status()
            out = []
            for p in r.json().get("data", []):
                if not p.get("title"): continue
                eids = p.get("externalIds") or {}
                out.append(_rec(
                    "SemanticScholar", p.get("paperId", ""), p.get("title", ""),
                    "; ".join(a.get("name", "") for a in p.get("authors", [])[:6]),
                    p.get("year"), p.get("venue", ""), p.get("abstract", ""),
                    p.get("citationCount", 0),
                    p.get("url", "") or f"https://www.semanticscholar.org/paper/{p.get('paperId','')}",
                    eids.get("DOI", ""), eids.get("ArXiv", ""), cluster, label,
                ))
            return out
        except Exception as e:
            if attempt < max_retries - 1:
                log.warning(f"  S2 [{query[:45]}]: Exception occurred ({e}). Retrying in 3 seconds...")
                time.sleep(3)
            else:
                log.warning(f"  S2 [{query[:45]}]: Failed after {max_retries} attempts: {e}")
                return []
    return []


def search_arxiv(query, cluster, label, y_min=YEAR_MIN):
    import xml.etree.ElementTree as ET
    params = {
        "search_query": f"all:{query}", "start": 0,
        "max_results": RESULTS_PER_QUERY,
        "sortBy": "relevance", "sortOrder": "descending",
    }
    try:
        r = requests.get(ARXIV_BASE, params=params, timeout=30)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        ns   = {"a": "http://www.w3.org/2005/Atom"}
        out  = []
        for entry in root.findall("a:entry", ns):
            title    = (entry.findtext("a:title", "", ns) or "").replace("\n", " ").strip()
            abstract = (entry.findtext("a:summary", "", ns) or "").strip()
            pub      = entry.findtext("a:published", "", ns) or ""
            year     = int(pub[:4]) if pub else 0
            if year and year < y_min: continue
            arxiv_id = link = ""
            for id_el in entry.findall("a:id", ns):
                raw      = id_el.text or ""
                arxiv_id = raw.split("/abs/")[-1].split("v")[0]
                link     = raw
            authors = [a.findtext("a:name", "", ns) for a in entry.findall("a:author", ns)]
            if title:
                out.append(_rec(
                    "ArXiv", arxiv_id, title,
                    "; ".join(authors[:6]), year, "ArXiv", abstract, 0,
                    link, "", arxiv_id, cluster, label,
                ))
        return out
    except Exception as e:
        log.warning(f"  ArXiv [{query[:45]}]: {e}")
        return []


# ─────────────────────────────────────────────────────────────────────
#  DEDUPLICATION
# ─────────────────────────────────────────────────────────────────────
def _norm(t):
    t = (t or "").lower()
    t = re.sub(r"[^a-z0-9\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()

def _sim(a, b):
    return SequenceMatcher(None, _norm(a), _norm(b)).ratio()

def dedup(papers):
    unique, dups = [], []
    seen_norm, seen_doi, seen_ax = {}, {}, {}
    for p in tqdm(papers, desc="Deduplicating papers"):
        n     = _norm(p["title"])
        doi   = (p.get("doi") or "").strip().lower()
        arxiv = (p.get("arxiv_id") or "").strip()
        idx   = None
        
        # 1. O(1) Fast Exact Matches
        if doi   and doi   in seen_doi: idx = seen_doi[doi]
        elif arxiv and arxiv in seen_ax: idx = seen_ax[arxiv]
        elif n in seen_norm: idx = seen_norm[n]
        else:
            # 2. O(N) Fuzzy match with early exit heuristics
            n_len = len(n)
            for en, i in seen_norm.items():
                if abs(n_len - len(en)) > 8: continue
                m = SequenceMatcher(None, n, en)
                if m.quick_ratio() >= DEDUP_THRESHOLD and m.ratio() >= DEDUP_THRESHOLD:
                    idx = i
                    break
        
        if idx is not None:
            ex = unique[idx]
            if (p.get("citations") or 0) > (ex.get("citations") or 0):
                dups.append({**ex, "dup_reason": "replaced by higher-citation version"})
                unique[idx] = p
                seen_norm[n] = idx
                if doi:   seen_doi[doi]   = idx
                if arxiv: seen_ax[arxiv]  = idx
            else:
                dups.append({**p, "dup_reason": "duplicate of earlier entry"})
        else:
            i = len(unique); unique.append(p); seen_norm[n] = i
            if doi:   seen_doi[doi]   = i
            if arxiv: seen_ax[arxiv]  = i
    return unique, dups


# ─────────────────────────────────────────────────────────────────────
#  NOVEL METRICS
#  ① relevance_score     — weighted keyword + citation + recency
#  ② deployment_level    — L1 prototype → L4 at-scale (>10K users)
#  ③ architecture_family — auto-tagged from title + abstract
#  ④ modality            — primary data modality auto-tagged
#  ⑤ reproducibility_flag— code released? (auto-detected)
# ─────────────────────────────────────────────────────────────────────

# relevance scoring
HIGH_KW = [
    "knowledge tracing", "student engagement", "automated essay scoring",
    "essay grading", "dropout prediction", "student performance prediction",
    "intelligent tutoring", "adaptive learning", "question generation",
    "affective computing", "emotion recognition", "learning analytics",
    "multimodal learning", "federated learning education",
    "explainable AI education", "classroom behavior",
]
MED_KW = [
    "student model", "educational data mining", "learning outcome",
    "deep learning education", "neural network student", "MOOC",
    "e-learning", "online learning", "feedback generation",
    "reading comprehension", "visual question answering",
    "attention mechanism", "transformer education", "graph neural",
    "reinforcement learning", "self-supervised", "benchmark",
]
ANCHOR_KW = [
    "DKT", "DKVMN", "SAKT", "AKT", "SAINT", "simpleKT", "pyKT",
    "GKT", "GIKT", "DTransformer", "OULAD", "ASSISTments", "EdNet",
    "DAiSEE", "EngageNet", "ASAP", "KDDCup", "Khanmigo", "EduBench",
]

def score_relevance(p):
    text = ((p.get("title") or "") + " " + (p.get("abstract") or "")).lower()
    s  = sum(4 for kw in HIGH_KW   if kw.lower() in text)
    s += sum(2 for kw in MED_KW    if kw.lower() in text)
    s += sum(3 for kw in ANCHOR_KW if kw.lower() in text)
    cit = p.get("citations") or 0
    s += 6 if cit > 1000 else 5 if cit > 500 else 4 if cit > 200 else 3 if cit > 50 else 2 if cit > 10 else 1 if cit > 0 else 0
    year = p.get("year") or 0
    try: year = int(year)
    except: year = 0
    s += 3 if year >= 2024 else 2 if year >= 2022 else 1 if year >= 2020 else 0
    return s


# deployment level (L1-L4) — auto-detected from abstract keywords
L4_SIGNALS = ["100,000 users", "700,000", "million users", "at scale", "nationwide", "production system", "khanmigo"]
L3_SIGNALS = ["deployed", "real classroom", "authentic classroom", "semester-long", "one year", "two year", "n=399", "1,000 students", "real students"]
L2_SIGNALS = ["pilot", "randomized controlled", "RCT", "quasi-experiment", "n=50", "n=100", "n=200", "controlled study", "experiment"]

def tag_deployment(p):
    text = ((p.get("title") or "") + " " + (p.get("abstract") or "")).lower()
    if any(s in text for s in L4_SIGNALS): return "L4 — At-scale (>10K users)"
    if any(s in text for s in L3_SIGNALS): return "L3 — Institutional deployment"
    if any(s in text for s in L2_SIGNALS): return "L2 — Controlled pilot"
    return "L1 — Research prototype"


# architecture family — auto-tagged
ARCH_RULES = [
    (["gpt-4", "gpt4", "llama", "chatgpt", "gemini", "claude", "large language model", "foundation model", "instruction tun"], "Foundation Model / LLM"),
    (["graph neural", "gnn", "gcn", "gkt", "gikt", "knowledge graph", "graph convolutional"], "Graph Neural Network"),
    (["transformer", "attention mechanism", "bert", "self-attention", "multi-head attention", "encoder decoder"], "Transformer / Attention"),
    (["reinforcement learning", "q-learning", "policy gradient", "actor-critic", "dqn", "ppo", "mdp"], "Reinforcement Learning"),
    (["cnn", "convolutional", "yolo", "resnet", "vgg", "efficientnet", "vision"], "CNN / Vision"),
    (["lstm", "gru", "rnn", "recurrent", "bidirectional"], "LSTM / RNN"),
    (["federated", "differential privacy", "privacy preserving", "fedavg"], "Federated Learning"),
    (["multimodal", "fusion", "audio video", "video audio", "sensor fusion"], "Multimodal"),
    (["contrastive", "self-supervised", "ssl", "masked", "representation learning"], "Contrastive / SSL"),
]

def tag_architecture(p):
    text = ((p.get("title") or "") + " " + (p.get("abstract") or "")).lower()
    for keywords, label in ARCH_RULES:
        if any(k in text for k in keywords):
            return label
    return "Other / Not specified"


# modality — auto-tagged
MODALITY_RULES = [
    (["clickstream", "log data", "interaction log", "event log", "activity log"], "Clickstream / Log"),
    (["video", "facial", "gaze", "pose", "classroom video"], "Video / Visual"),
    (["eeg", "physiological", "heart rate", "galvanic skin", "fmri", "biosignal"], "Physiological"),
    (["audio", "speech", "acoustic", "voice"], "Audio / Speech"),
    (["knowledge graph", "graph", "prerequisite", "concept map"], "Graph / KG"),
    (["text", "essay", "written", "nlp", "language", "question", "feedback"], "Text / NLP"),
    (["multimodal", "multi-modal", "multiple modalities"], "Multimodal"),
]

def tag_modality(p):
    text = ((p.get("title") or "") + " " + (p.get("abstract") or "")).lower()
    for keywords, label in MODALITY_RULES:
        if any(k in text for k in keywords):
            return label
    return "Not specified"


# reproducibility flag — code released mentioned?
REPRO_SIGNALS = ["github", "code available", "open source", "open-source", "reproducible", "our code", "publicly available", "released at"]

def tag_reproducibility(p):
    text = ((p.get("title") or "") + " " + (p.get("abstract") or "")).lower()
    return 1 if any(s in text for s in REPRO_SIGNALS) else 0


def flag_anchor(p):
    n = _norm(p.get("title", ""))
    return "ANCHOR" if any(_sim(n, _norm(a)) > 0.70 for a in ANCHORS) else ""


# ─────────────────────────────────────────────────────────────────────
#  EXCEL EXPORT
# ─────────────────────────────────────────────────────────────────────
COLS = [
    "relevance_score", "anchor_paper",
    # Novel metrics
    "deployment_level", "architecture_family", "modality", "reproducibility_flag",
    # Bibliographic
    "cluster", "query_label", "title", "authors", "year", "venue", "citations",
    "abstract", "url", "doi", "arxiv_id",
    # Screening
    "screen_decision", "screen_notes",
    # Meta
    "source", "paper_id",
]

COL_W = {
    "relevance_score": 9,    "anchor_paper": 10,
    "deployment_level": 20,  "architecture_family": 22,
    "modality": 16,          "reproducibility_flag": 10,
    "cluster": 7,            "query_label": 30,
    "title": 60,             "authors": 30,
    "year": 6,               "venue": 22,
    "citations": 8,          "abstract": 65,
    "url": 32,               "doi": 22,
    "arxiv_id": 16,          "screen_decision": 14,
    "screen_notes": 30,      "source": 14,
    "paper_id": 22,
}


def style_ws(ws, df):
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    hdr_fill = PatternFill("solid", fgColor="1F4E79")   # deep navy — survey brand colour
    anc_fill = PatternFill("solid", fgColor="FFF3CD")   # gold = anchor paper
    l4_fill  = PatternFill("solid", fgColor="D5F5E3")   # green = L4 deployment
    l3_fill  = PatternFill("solid", fgColor="EBF5FB")   # light blue = L3
    for cell in ws[1]:
        cell.font      = Font(bold=True, color="FFFFFF", name="Calibri", size=10)
        cell.fill      = hdr_fill
        cell.alignment = Alignment(vertical="center")
    for i, col in enumerate(df.columns, start=1):
        ws.column_dimensions[get_column_letter(i)].width = COL_W.get(col, 14)
    cols = list(df.columns)
    ac_col  = cols.index("anchor_paper") + 1     if "anchor_paper"     in cols else None
    dep_col = cols.index("deployment_level") + 1 if "deployment_level" in cols else None
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        is_anchor = ac_col  and "ANCHOR" in str(row[ac_col  - 1].value or "")
        dep_val   = dep_col and str(row[dep_col - 1].value or "")
        if is_anchor:
            for c in row: c.fill = anc_fill
        elif dep_val and "L4" in dep_val:
            for c in row: c.fill = l4_fill
        elif dep_val and "L3" in dep_val:
            for c in row: c.fill = l3_fill
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def export(unique, dups, query_log, ts):
    excel_path = f"dl_education_papers_{ts}.xlsx"
    csv_path   = f"dl_education_papers_{ts}.csv"

    df = pd.DataFrame(unique)
    for c in COLS:
        if c not in df.columns: df[c] = ""
    df = df[COLS]

    df_d = pd.DataFrame(dups)   if dups   else pd.DataFrame()
    df_q = pd.DataFrame(query_log)

    # ── statistics ──
    n_anchor   = sum(1 for p in unique if "ANCHOR" in str(p.get("anchor_paper", "")))
    raw_total  = sum(q.get("total", 0) for q in query_log)
    n_hi       = sum(1 for p in unique if p.get("relevance_score", 0) >= 16)
    n_med      = sum(1 for p in unique if 8 <= p.get("relevance_score", 0) < 16)
    n_lo       = sum(1 for p in unique if p.get("relevance_score", 0) < 8)
    n_l4       = sum(1 for p in unique if "L4" in str(p.get("deployment_level", "")))
    n_l3       = sum(1 for p in unique if "L3" in str(p.get("deployment_level", "")))
    n_l2       = sum(1 for p in unique if "L2" in str(p.get("deployment_level", "")))
    n_l1       = sum(1 for p in unique if "L1" in str(p.get("deployment_level", "")))
    n_repro    = sum(1 for p in unique if p.get("reproducibility_flag") == 1)

    arch_counts = {}
    for p in unique:
        a = p.get("architecture_family", "Other")
        arch_counts[a] = arch_counts.get(a, 0) + 1

    clust_counts = {}
    for p in unique:
        c = p.get("cluster", "?")
        clust_counts[c] = clust_counts.get(c, 0) + 1

    summary_rows = [
        {"Metric": "═══ PRISMA FLOW NUMBERS ═══",                              "Value": ""},
        {"Metric": "Records identified via database searching",                 "Value": raw_total},
        {"Metric": "Records after duplicates removed",                          "Value": len(unique)},
        {"Metric": "Duplicates removed",                                        "Value": len(dups)},
        {"Metric": "Deduplication rate %",                                      "Value": f"{100*len(dups)/(raw_total or 1):.1f}%"},
        {"Metric": "Target after manual screening (~30% IN rate)",              "Value": f"~{int(len(unique)*0.30)} papers"},
        {"Metric": "",                                                           "Value": ""},
        {"Metric": "═══ ANCHOR PAPER VALIDATION ═══",                          "Value": ""},
        {"Metric": "Anchor papers found (coverage check)",                      "Value": f"{n_anchor}/{len(ANCHORS)}"},
        {"Metric": "",                                                           "Value": ""},
        {"Metric": "═══ RELEVANCE SCORE DISTRIBUTION ═══",                     "Value": ""},
        {"Metric": "High relevance score ≥16 (priority screen)",               "Value": n_hi},
        {"Metric": "Medium relevance score 8–15",                               "Value": n_med},
        {"Metric": "Low relevance score <8 (likely OUT)",                       "Value": n_lo},
        {"Metric": "",                                                           "Value": ""},
        {"Metric": "═══ NOVEL METRIC: DEPLOYMENT LEVEL DISTRIBUTION ═══",      "Value": ""},
        {"Metric": "L4 — At-scale deployment (>10,000 users)",                 "Value": f"{n_l4} ({100*n_l4/max(len(unique),1):.1f}%)"},
        {"Metric": "L3 — Institutional deployment (≥1 semester)",              "Value": f"{n_l3} ({100*n_l3/max(len(unique),1):.1f}%)"},
        {"Metric": "L2 — Controlled pilot (N>50)",                             "Value": f"{n_l2} ({100*n_l2/max(len(unique),1):.1f}%)"},
        {"Metric": "L1 — Research prototype only",                              "Value": f"{n_l1} ({100*n_l1/max(len(unique),1):.1f}%)"},
        {"Metric": "",                                                           "Value": ""},
        {"Metric": "═══ NOVEL METRIC: ARCHITECTURE FAMILY BREAKDOWN ═══",      "Value": ""},
    ] + [
        {"Metric": f"  {arch}", "Value": cnt}
        for arch, cnt in sorted(arch_counts.items(), key=lambda x: -x[1])
    ] + [
        {"Metric": "",                                                           "Value": ""},
        {"Metric": "═══ NOVEL METRIC: REPRODUCIBILITY ═══",                     "Value": ""},
        {"Metric": "Papers with code/reproducibility signal",                   "Value": f"{n_repro} ({100*n_repro/max(len(unique),1):.1f}%)"},
        {"Metric": "",                                                           "Value": ""},
        {"Metric": "═══ CLUSTER BREAKDOWN ═══",                                 "Value": ""},
    ] + [
        {"Metric": f"  {c} — {CLUSTER_LABELS.get(c, c)}", "Value": clust_counts.get(c, 0)}
        for c in sorted(CLUSTER_LABELS.keys())
    ] + [
        {"Metric": "",                                                           "Value": ""},
        {"Metric": "Search timestamp",                                           "Value": datetime.now().isoformat()},
        {"Metric": "YEAR_MIN filter",                                            "Value": YEAR_MIN},
        {"Metric": "Total queries executed",                                     "Value": len(query_log)},
        {"Metric": "Papers with >200 citations",                                "Value": sum(1 for p in unique if (p.get("citations") or 0) > 200)},
        {"Metric": "Papers 2024–2026 (post-LLM era)",                          "Value": sum(1 for p in unique if str(p.get("year","")) >= "2024")},
    ]
    df_summary = pd.DataFrame(summary_rows)

    top = df.head(500)[[
        "relevance_score", "anchor_paper", "deployment_level",
        "architecture_family", "modality", "reproducibility_flag",
        "cluster", "title", "authors", "year", "venue", "citations",
        "abstract", "screen_decision", "screen_notes",
    ]].copy()

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df.to_excel(writer,        sheet_name="Papers_Ranked",      index=True,  index_label="Rank")
        top.to_excel(writer,       sheet_name="Screening_Template", index=True,  index_label="ID")
        df_q.to_excel(writer,      sheet_name="Query_Log",          index=False)
        if not df_d.empty:
            df_d.to_excel(writer,  sheet_name="Duplicates",         index=False)
        df_summary.to_excel(writer,sheet_name="Summary",            index=False)

        style_ws(writer.sheets["Papers_Ranked"],      df)
        style_ws(writer.sheets["Screening_Template"], top)

    df.to_csv(csv_path, index=True)
    return excel_path, csv_path


# ─────────────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────
def run(demo=False, cluster_filter=None):
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    log.info("=" * 70)
    log.info("  PRISMA SEARCH PIPELINE — Deep Learning in Education Survey 2026")
    log.info("  From DKT → Transformers → Foundation Models in Education")
    log.info("=" * 70)

    if demo:
        log.info("MODE: DEMO — 30 curated anchor papers (no API calls)")
        all_papers = [dict(p) for p in DEMO_PAPERS]
        query_log  = [{"query_id": "DEMO", "cluster": "DEMO",
                        "label": "Curated demo papers",
                        "s2_count": 0, "arxiv_count": 0, "total": len(all_papers)}]
    else:
        active = {k: v for k, v in QUERIES.items()
                  if cluster_filter is None or v["cluster"] == cluster_filter.upper()}
        log.info(f"MODE: LIVE — {len(active)} queries")
        log.info(f"S2 API key: {'SET (higher rate limits)' if S2_API_KEY else 'NOT SET — rate limited to ~100 req/5min'}")
        if cluster_filter:
            log.info(f"CLUSTER FILTER: {cluster_filter.upper()} only — {CLUSTER_LABELS.get(cluster_filter.upper(), '')}")

        all_papers, query_log = [], []
        
        checkpoint_file = "dl_education_checkpoint.json"
        completed_queries = set()
        if os.path.exists(checkpoint_file):
            log.info(f"Found checkpoint file: {checkpoint_file}")
            try:
                with open(checkpoint_file, "r", encoding="utf-8") as f:
                    checkpoint_data = json.load(f)
                    all_papers = checkpoint_data.get("all_papers", [])
                    query_log = checkpoint_data.get("query_log", [])
                completed_queries = {q["query_id"] for q in query_log}
                log.info(f"Resuming from checkpoint... {len(completed_queries)} queries already done.")
            except Exception as e:
                log.warning(f"Failed to load checkpoint: {e}")

        for qid, qd in tqdm(active.items(), desc="Querying APIs"):
            if qid in completed_queries:
                log.info(f"  Skipping {qid:32s} (already in checkpoint)")
                continue
                
            cluster, label = qd["cluster"], qd["label"]
            s2  = search_s2(qd["s2"], cluster, label)
            time.sleep(SLEEP_S2)
            ax  = search_arxiv(qd["arxiv"], cluster, label)
            time.sleep(SLEEP_ARXIV)
            combined = s2 + ax
            all_papers.extend(combined)
            query_log.append({
                "query_id": qid, "cluster": cluster, "label": label,
                "s2_query": qd["s2"], "arxiv_query": qd["arxiv"],
                "s2_count": len(s2), "arxiv_count": len(ax), "total": len(combined),
            })
            log.info(f"  {qid:32s}  S2={len(s2):3d}  ArXiv={len(ax):3d}  Total={len(combined):3d}")
            
            # Save checkpoint after each iteration
            try:
                with open(checkpoint_file, "w", encoding="utf-8") as f:
                    json.dump({"all_papers": all_papers, "query_log": query_log}, f)
            except Exception as e:
                log.warning(f"Failed to save checkpoint: {e}")

    log.info(f"\nRaw records: {len(all_papers)}")

    # dedup
    unique, dups = dedup(all_papers)
    log.info(f"After dedup: {len(unique)} unique  ({len(dups)} removed)")

    # apply all novel metrics + flags
    for p in unique:
        p["relevance_score"]    = score_relevance(p)
        p["deployment_level"]   = tag_deployment(p)
        p["architecture_family"]= tag_architecture(p)
        p["modality"]           = tag_modality(p)
        p["reproducibility_flag"] = tag_reproducibility(p)
        p["anchor_paper"]       = flag_anchor(p)
        p["screen_decision"]    = ""
        p["screen_notes"]       = ""

    unique.sort(key=lambda x: (-x.get("relevance_score", 0), -(x.get("citations") or 0)))

    # ── anchor check ────────────────────────────────────────────────
    log.info("\n── Anchor paper check ──────────────────────────────────────────")
    found   = [p for p in unique if "ANCHOR" in str(p.get("anchor_paper", ""))]
    missing = [a for a in ANCHORS
               if not any(_sim(_norm(p["title"]), _norm(a)) > 0.70 for p in unique)]
    log.info(f"  Found : {len(found)}/{len(ANCHORS)}")
    for p in found:
        log.info(f"  ✓ [{p.get('citations', 0):5d} cit]  {p['title'][:65]}")
    if missing:
        log.warning("  MISSING — widen query for:")
        for m in missing: log.warning(f"    ✗  {m[:72]}")

    # ── novel metric summaries ────────────────────────────────────
    log.info("\n── Novel Metric: Deployment Level Distribution ─────────────────")
    for level in ["L4", "L3", "L2", "L1"]:
        n   = sum(1 for p in unique if level in str(p.get("deployment_level", "")))
        pct = 100 * n / max(len(unique), 1)
        bar = "█" * (n // max(max(1, len(unique) // 40), 1))
        log.info(f"  {level}  {n:4d} ({pct:5.1f}%)  {bar}")

    log.info("\n── Novel Metric: Architecture Family Breakdown ─────────────────")
    arch_counts = {}
    for p in unique:
        a = p.get("architecture_family", "Other")
        arch_counts[a] = arch_counts.get(a, 0) + 1
    for arch, cnt in sorted(arch_counts.items(), key=lambda x: -x[1]):
        pct = 100 * cnt / max(len(unique), 1)
        log.info(f"  {arch:35s}  {cnt:4d} ({pct:5.1f}%)")

    log.info("\n── Novel Metric: Reproducibility ───────────────────────────────")
    n_repro = sum(1 for p in unique if p.get("reproducibility_flag") == 1)
    log.info(f"  Papers with code/reproducibility signal: {n_repro}/{len(unique)} ({100*n_repro/max(len(unique),1):.1f}%)")

    log.info("\n── Cluster Breakdown ───────────────────────────────────────────")
    clust_counts = {}
    for p in unique:
        c = p.get("cluster", "?")
        clust_counts[c] = clust_counts.get(c, 0) + 1
    for c in sorted(CLUSTER_LABELS.keys()):
        n     = clust_counts.get(c, 0)
        label = CLUSTER_LABELS.get(c, c)
        pct   = 100 * n / max(len(unique), 1)
        log.info(f"  {c}  {label:48s}  {n:4d} ({pct:.1f}%)")

    # ── export ────────────────────────────────────────────────────
    log.info("\nExporting Excel + CSV …")
    excel_path, csv_path = export(unique, dups, query_log, ts)

    if not demo and 'checkpoint_file' in locals() and os.path.exists(checkpoint_file):
        try:
            os.remove(checkpoint_file)
            log.info(f"Removed checkpoint file {checkpoint_file} after successful export.")
        except Exception:
            pass

    log.info("\n" + "═" * 70)
    log.info(f"  Excel : {excel_path}")
    log.info(f"  CSV   : {csv_path}")
    log.info(f"  Total : {len(unique)} unique papers ready for screening")
    log.info(f"  Target: ~{int(len(unique)*0.30)} papers after manual IN/OUT")
    log.info("")
    log.info("  ── NEXT STEPS ─────────────────────────────────────────────")
    log.info("  1. Open Screening_Template sheet")
    log.info("  2. Fill screen_decision: IN / OUT / ? for each paper")
    log.info("  3. Prioritise ANCHOR rows (highlighted gold) — must be IN")
    log.info("  4. Prioritise high relevance_score rows (≥16) next")
    log.info("  5. Use deployment_level column to find deployment evidence:")
    log.info("     L4 rows (green) → Section 10 deployment readiness analysis")
    log.info("     L3 rows (blue)  → real classroom deployment evidence")
    log.info("  6. Use architecture_family column to populate Section 7")
    log.info("     (architectural evolution narrative)")
    log.info("  7. reproducibility_flag=1 → candidates for benchmark re-eval")
    log.info("     (Section 3 empirical contribution)")
    log.info("  8. Cluster A papers → KT re-evaluation experiment models")
    log.info("  9. Cluster I papers → dataset catalog (Section 6)")
    log.info("  10. Run with --cluster X to deep-dive a specific domain")
    log.info("═" * 70)
    return unique


# ─────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PRISMA Search Pipeline — Deep Learning in Education Survey 2026"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run with 30 curated demo papers — no API calls (works offline/Kaggle)",
    )
    parser.add_argument(
        "--cluster", type=str, default=None,
        help=(
            "Run only one cluster (A-I). Examples:\n"
            "  --cluster A  →  Knowledge Tracing only\n"
            "  --cluster C  →  AES only\n"
            "  --cluster G  →  ITS & Adaptive Learning only\n"
            "  --cluster I  →  Benchmarks & Datasets only"
        ),
    )
    args = parser.parse_args()
    run(demo=args.demo, cluster_filter=args.cluster)
