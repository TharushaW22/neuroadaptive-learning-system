# topic_bank.py
import json as _json
from llm.client import chat, LLMUnavailable

TOPIC_KEYWORDS = {
    "dna":            ["dna", "deoxyribonucleic", "nucleotide", "base pair", "double helix"],
    "rna":            ["rna", "ribonucleic", "mrna", "trna", "transcription", "translation"],
    "mitosis":        ["mitosis", "prophase", "metaphase", "anaphase", "telophase"],
    "meiosis":        ["meiosis", "gamete", "crossing over", "haploid"],
    "photosynthesis": ["photosynthesis", "chloroplast", "calvin", "light reaction"],
    "respiration":    ["respiration", "glycolysis", "krebs", "mitochondria", "atp"],
    "blood":          ["blood", "red blood", "rbc", "hemoglobin", "circulation",
                       "white blood", "platelet", "plasma"],
    "protein":        ["protein synthesis", "amino acid", "ribosome", "polypeptide"],
    "enzyme":         ["enzyme", "catalyst", "substrate", "active site"],
    "cell":           ["organelle", "cell membrane", "cytoplasm", "nucleus", "vacuole", "lysosome"],
    "genetics":       ["genetic", "allele", "phenotype", "genotype", "punnett", "inheritance"],
    "evolution":      ["evolution", "darwin", "natural selection", "fossil", "mutation"],
    "nervous":        ["nervous", "neuron", "synapse", "brain", "nerve"],
    "immune":         ["immune", "antibody", "pathogen", "b cell", "t cell", "vaccine"],
    "hormone":        ["hormone", "insulin", "pituitary", "thyroid", "adrenaline"],
}

TOPIC_QUESTION_BANK = {
    "dna": {
        "name": "DNA",
        "questions": [
            {"q": "What is the main function of DNA?", "bloom": "Remember",
             "options": ["Store genetic information", "Produce energy",
                         "Build cell walls", "Transport oxygen"],
             "correct": "Store genetic information"},
            {"q": "During which phase of the cell cycle does DNA replication occur?", "bloom": "Understand",
             "options": ["Prophase", "S phase", "Anaphase", "Telophase"],
             "correct": "S phase"},
            {"q": "If a DNA strand has 30% Adenine, what percentage is Guanine?", "bloom": "Apply",
             "options": ["20%", "30%", "40%", "10%"],
             "correct": "20%"},
        ],
    },
    "rna": {
        "name": "RNA",
        "questions": [
            {"q": "What sugar is found in RNA?", "bloom": "Remember",
             "options": ["Deoxyribose", "Ribose", "Glucose", "Fructose"],
             "correct": "Ribose"},
            {"q": "Which base is found in RNA but NOT in DNA?", "bloom": "Remember",
             "options": ["Adenine", "Thymine", "Uracil", "Guanine"],
             "correct": "Uracil"},
            {"q": "What is the main role of mRNA?", "bloom": "Understand",
             "options": ["Carry amino acids",
                         "Carry genetic message from DNA to ribosome",
                         "Form the ribosome", "Store energy"],
             "correct": "Carry genetic message from DNA to ribosome"},
        ],
    },
    "mitosis": {
        "name": "Mitosis",
        "questions": [
            {"q": "What is the main result of mitosis?", "bloom": "Understand",
             "options": ["Two identical cells", "Four different cells",
                         "One cell", "No cells"],
             "correct": "Two identical cells"},
            {"q": "During which phase do chromosomes align at the cell's center?", "bloom": "Remember",
             "options": ["Prophase", "Metaphase", "Anaphase", "Telophase"],
             "correct": "Metaphase"},
            {"q": "What is the correct order of mitosis stages?", "bloom": "Apply",
             "options": ["Prophase, Metaphase, Anaphase, Telophase",
                         "Metaphase, Prophase, Telophase, Anaphase",
                         "Anaphase, Metaphase, Prophase, Telophase",
                         "Telophase, Anaphase, Metaphase, Prophase"],
             "correct": "Prophase, Metaphase, Anaphase, Telophase"},
        ],
    },
    "meiosis": {
        "name": "Meiosis",
        "questions": [
            {"q": "How many cells does meiosis produce?", "bloom": "Remember",
             "options": ["Two", "Three", "Four", "Eight"],
             "correct": "Four"},
            {"q": "What is the main purpose of meiosis?", "bloom": "Understand",
             "options": ["Growth", "Repair", "Produce gametes", "Produce energy"],
             "correct": "Produce gametes"},
            {"q": "What is 'crossing over'?", "bloom": "Understand",
             "options": ["Chromosomes condensing", "DNA replicating",
                         "Homologous chromosomes exchanging segments",
                         "Cells dividing"],
             "correct": "Homologous chromosomes exchanging segments"},
        ],
    },
    "photosynthesis": {
        "name": "Photosynthesis",
        "questions": [
            {"q": "Where does photosynthesis occur?", "bloom": "Remember",
             "options": ["Mitochondria", "Chloroplast", "Nucleus", "Ribosome"],
             "correct": "Chloroplast"},
            {"q": "What gas is released during photosynthesis?", "bloom": "Remember",
             "options": ["Carbon dioxide", "Nitrogen", "Oxygen", "Hydrogen"],
             "correct": "Oxygen"},
            {"q": "What are the main inputs of photosynthesis?", "bloom": "Understand",
             "options": ["Glucose and oxygen", "Carbon dioxide and water",
                         "ATP and glucose", "Nitrogen and water"],
             "correct": "Carbon dioxide and water"},
        ],
    },
    "respiration": {
        "name": "Cellular respiration",
        "questions": [
            {"q": "What is the main product of cellular respiration?", "bloom": "Understand",
             "options": ["Glucose", "ATP", "Oxygen", "DNA"],
             "correct": "ATP"},
            {"q": "Where does the Krebs cycle occur?", "bloom": "Remember",
             "options": ["Cytoplasm", "Nucleus", "Mitochondrial matrix", "Ribosome"],
             "correct": "Mitochondrial matrix"},
            {"q": "What gas is consumed during cellular respiration?", "bloom": "Remember",
             "options": ["Oxygen", "Nitrogen", "Carbon dioxide", "Hydrogen"],
             "correct": "Oxygen"},
        ],
    },
    "blood": {
        "name": "Red blood cells and circulation",
        "questions": [
            {"q": "What is the main function of red blood cells?", "bloom": "Understand",
             "options": ["Transport oxygen", "Produce hormones",
                         "Fight infection", "Digest food"],
             "correct": "Transport oxygen"},
            {"q": "What molecule inside red blood cells carries oxygen?", "bloom": "Remember",
             "options": ["Hemoglobin", "Insulin", "Collagen", "Keratin"],
             "correct": "Hemoglobin"},
            {"q": "What is the approximate lifespan of a red blood cell?", "bloom": "Remember",
             "options": ["120 days", "10 days", "1 year", "24 hours"],
             "correct": "120 days"},
        ],
    },
    "protein": {
        "name": "Protein synthesis",
        "questions": [
            {"q": "What monomers make up proteins?", "bloom": "Remember",
             "options": ["Fatty acids", "Amino acids", "Nucleotides", "Monosaccharides"],
             "correct": "Amino acids"},
            {"q": "Where does translation occur?", "bloom": "Remember",
             "options": ["Nucleus", "Ribosome", "Mitochondria", "Golgi apparatus"],
             "correct": "Ribosome"},
            {"q": "Which molecule carries amino acids to the ribosome?", "bloom": "Understand",
             "options": ["mRNA", "tRNA", "rRNA", "DNA"],
             "correct": "tRNA"},
        ],
    },
    "enzyme": {
        "name": "Enzymes",
        "questions": [
            {"q": "What does an enzyme do to a chemical reaction?", "bloom": "Understand",
             "options": ["Slows it down", "Speeds it up",
                         "Stops it", "Reverses it"],
             "correct": "Speeds it up"},
            {"q": "What is the region where the substrate binds called?", "bloom": "Remember",
             "options": ["Allosteric site", "Active site",
                         "Binding pocket", "Receptor"],
             "correct": "Active site"},
            {"q": "What happens to most enzymes at very high temperatures?", "bloom": "Analyze",
             "options": ["They speed up", "They denature",
                         "They double", "They stay the same"],
             "correct": "They denature"},
        ],
    },
    "cell": {
        "name": "Cell structure",
        "questions": [
            {"q": "Which organelle is the site of ATP production?", "bloom": "Remember",
             "options": ["Nucleus", "Mitochondria", "Ribosome", "Golgi apparatus"],
             "correct": "Mitochondria"},
            {"q": "What controls what enters and exits the cell?", "bloom": "Understand",
             "options": ["Cytoplasm", "Cell membrane", "Nucleus", "Vacuole"],
             "correct": "Cell membrane"},
            {"q": "Which organelle contains digestive enzymes?", "bloom": "Remember",
             "options": ["Lysosome", "Ribosome", "Nucleolus", "Centriole"],
             "correct": "Lysosome"},
        ],
    },
    "genetics": {
        "name": "Genetics",
        "questions": [
            {"q": "What is the term for different forms of the same gene?", "bloom": "Remember",
             "options": ["Chromosomes", "Alleles", "Codons", "Ribosomes"],
             "correct": "Alleles"},
            {"q": "What term describes the physical expression of a trait?", "bloom": "Remember",
             "options": ["Genotype", "Phenotype", "Karyotype", "Allele"],
             "correct": "Phenotype"},
            {"q": "In a cross Aa x Aa, what fraction of offspring are typically recessive?", "bloom": "Apply",
             "options": ["0", "1/2", "1/4", "All"],
             "correct": "1/4"},
        ],
    },
    "evolution": {
        "name": "Evolution",
        "questions": [
            {"q": "What did Darwin call the process by which favourable traits spread?", "bloom": "Remember",
             "options": ["Mutation", "Natural selection", "Genetic drift", "Migration"],
             "correct": "Natural selection"},
            {"q": "What is a change in DNA sequence called?", "bloom": "Remember",
             "options": ["Replication", "Mutation", "Transcription", "Translation"],
             "correct": "Mutation"},
            {"q": "What are the preserved remains of ancient organisms called?", "bloom": "Remember",
             "options": ["Artifacts", "Fossils", "Minerals", "Sediments"],
             "correct": "Fossils"},
        ],
    },
    "nervous": {
        "name": "Nervous system",
        "questions": [
            {"q": "What is the basic functional unit of the nervous system?", "bloom": "Remember",
             "options": ["Neuron", "Synapse", "Axon", "Ganglion"],
             "correct": "Neuron"},
            {"q": "What part of the neuron receives incoming signals?", "bloom": "Understand",
             "options": ["Axon", "Dendrites", "Myelin sheath", "Terminal"],
             "correct": "Dendrites"},
            {"q": "What is the gap between two neurons called?", "bloom": "Remember",
             "options": ["Node", "Synapse", "Gap junction", "Vesicle"],
             "correct": "Synapse"},
        ],
    },
    "immune": {
        "name": "Immune system",
        "questions": [
            {"q": "Which cells produce antibodies?", "bloom": "Remember",
             "options": ["B cells", "T cells", "Macrophages", "Platelets"],
             "correct": "B cells"},
            {"q": "What is the first line of defence against pathogens?", "bloom": "Understand",
             "options": ["Antibodies", "Skin and mucous membranes",
                         "T cells", "Bone marrow"],
             "correct": "Skin and mucous membranes"},
            {"q": "What is the process of white blood cells engulfing pathogens called?", "bloom": "Remember",
             "options": ["Osmosis", "Phagocytosis", "Diffusion", "Apoptosis"],
             "correct": "Phagocytosis"},
        ],
    },
    "hormone": {
        "name": "Hormones",
        "questions": [
            {"q": "Which gland is known as the master gland?", "bloom": "Remember",
             "options": ["Thyroid", "Adrenal", "Pituitary", "Pancreas"],
             "correct": "Pituitary"},
            {"q": "Which hormone regulates blood glucose?", "bloom": "Understand",
             "options": ["Insulin", "Adrenaline", "Thyroxine", "Cortisol"],
             "correct": "Insulin"},
            {"q": "Hormones are transported mainly via which system?", "bloom": "Understand",
             "options": ["Nervous system", "Circulatory system",
                         "Lymphatic system", "Digestive system"],
             "correct": "Circulatory system"},
        ],
    },
    "general": {
        "name": "General biology",
        "questions": [
            {"q": "What is the basic unit of life?", "bloom": "Remember",
             "options": ["Atom", "Molecule", "Cell", "Organ"],
             "correct": "Cell"},
            {"q": "What organelle produces most of the cell's ATP?", "bloom": "Remember",
             "options": ["Nucleus", "Mitochondria", "Ribosome", "Golgi"],
             "correct": "Mitochondria"},
            {"q": "What is the process by which cells make proteins called?", "bloom": "Understand",
             "options": ["Photosynthesis", "Respiration",
                         "Protein synthesis", "Replication"],
             "correct": "Protein synthesis"},
        ],
    },
}

def detect_topic(messages) -> str:
    """Scan user messages and return the best-matching topic key."""
    user_text = " ".join(
        m["content"].lower() for m in messages if m.get("role") == "user"
    )
    if not user_text.strip():
        return "general"
    scores = {
        topic: sum(1 for kw in kws if kw in user_text)
        for topic, kws in TOPIC_KEYWORDS.items()
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general"


def session_topic_hint(messages) -> str:
    """Return the first substantive user message as a topic anchor."""
    for m in messages:
        if m.get("role") == "user":
            text = m.get("content", "").strip()
            if len(text.split()) >= 3:
                return text
    return ""


def generate_posttest_with_llm(messages) -> dict:
    """
    Ask the LLM to write 3 MCQs based on the student's session.
    Returns the same schema as TOPIC_QUESTION_BANK entries.
    Falls back to the 'general' bank if the LLM fails or returns bad JSON.
    """
    transcript = "\n".join(
        f"{m['role']}: {m['content'][:300]}"
        for m in messages[-6:]
        if m.get("role") in ("user", "assistant") and m.get("content")
    )

    prompt = f"""You are an exam writer for a biology tutor.

Below is a short transcript of a tutoring session between a student and an AI tutor.

--- TRANSCRIPT START ---
{transcript}
--- TRANSCRIPT END ---

Task:
Generate exactly 3 multiple-choice questions (4 options each) that test the
student's understanding of the SPECIFIC TOPIC discussed in the transcript.

Requirements:
- Detect the main topic from the transcript.
- Every question must be about that topic.
- Exactly 4 options per question.
- Mark one option as the correct answer.
- Assign a Bloom's Taxonomy level to each question ("Remember", "Understand", "Apply", or "Analyze").
- Aim for higher-order thinking: One question should be "Apply" or "Analyze".
- Do NOT ask about the tutor's teaching strategy or the student's state.
- Keep each question short and clear.

Return ONLY valid JSON in this exact shape, no commentary:
{{
  "name": "<short topic name>",
  "questions": [
    {{"q": "<q1>", "bloom": "Remember", "options": ["a","b","c","d"], "correct": "<exact correct option text>"}},
    {{"q": "<q2>", "bloom": "Understand", "options": ["a","b","c","d"], "correct": "<exact correct option text>"}},
    {{"q": "<q3>", "bloom": "Apply", "options": ["a","b","c","d"], "correct": "<exact correct option text>"}}
  ]
}}"""

    try:
        text, _ = chat([{"role": "user", "content": prompt}])
    except LLMUnavailable:
        return TOPIC_QUESTION_BANK["general"]

    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        data = _json.loads(text[start:end])
        if (
            isinstance(data.get("name"), str)
            and isinstance(data.get("questions"), list)
            and len(data["questions"]) == 3
            and all(
                isinstance(q.get("q"), str)
                and isinstance(q.get("options"), list)
                and len(q["options"]) == 4
                and isinstance(q.get("correct"), str)
                and q["correct"] in q["options"]
                and isinstance(q.get("bloom"), str)
                for q in data["questions"]
            )
        ):
            return data
    except (ValueError, _json.JSONDecodeError, KeyError):
        pass

    return TOPIC_QUESTION_BANK["general"]