# Mohler ASAG Dataset

This project uses [**nkazi/MohlerASAG** on Hugging Face](https://huggingface.co/datasets/nkazi/MohlerASAG), a Parquet distribution of the **2011 Mohler ASAG dataset**. Mohler ASAG is a benchmark for *automatic short answer grading*: given a question, an instructor's reference answer, and a student's answer, a model estimates the quality of the student response. The data comes from an introductory data structures course at the University of North Texas. The 2011 release extends the earlier 2009 dataset.

| Characteristic | Description |
| --- | --- |
| Language and domain | English; introductory computer science and data structures |
| Size | 2,442 student responses to 87 question instances |
| Question types | 81 open-ended questions (2,273 responses) and 6 closed-ended selection or ordering questions (169 responses) |
| Assessments | 10 assignments and 2 exams |
| Grading | Two human graders per answer; `score_avg` is the target score on a 0–5 scale |
| Distribution | Parquet files on Hugging Face; [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license |

## Data structure

The Hugging Face repository provides four configurations:

| Configuration | Contents |
| --- | --- |
| `raw` | Original student answers as written. |
| `cleaned` | Text cleaned and sentence-tokenized by the dataset authors. |
| `parsed` | Dependency parser output with additional postprocessing. |
| `annotations` | Manual annotations for a sample of 32 student answers. |

The `raw`, `cleaned`, and `parsed` configurations each have `open_ended` and `close_ended` splits. A row in these configurations has the following fields:

| Field | Meaning |
| --- | --- |
| `id` | Answer identifier, such as `E01.Q01.A00` (exercise, question, answer). |
| `question` | Question shown to the student. |
| `instructor_answer` | Instructor's reference answer. |
| `student_answer` | Student's response. |
| `score_grader_1`, `score_grader_2` | Scores assigned by the two human graders. |
| `score_avg` | Average score after scale normalization; always in the 0–5 range. |

Assignments were graded on a 0–5 scale. The two exams were originally graded on a 0–10 scale; their scores were converted to 0–5 before `score_avg` was calculated. Individual grader score columns can therefore retain the original exam scale. The source also contains some repeated question-and-answer text with different average scores.

## Use in this project

The [V3 Colab notebook](../notebooks/ASAG_NLI_QuestionAware_v3.ipynb), like the earlier MiniLM notebooks, downloads the **raw** `open_ended` and `close_ended` Parquet files directly from the linked Hugging Face repository (`data/raw-oe-00001.parquet` and `data/raw-ce-00001.parquet`). The source dataset does not need to be copied into this directory.

For training, the notebook removes exact repeats with the same question, student answer, and average score; its recorded run reduces 2,442 source rows to **2,349 rows**. It then decodes HTML entities, strips tags, normalizes Unicode and whitespace, and creates a training label as `score_avg / 5`, in the range 0–1. Train, validation, and test sets are split **by question** so answers to the same question stay in one partition. See the [training notebook guide](../notebooks/README.md) for the model workflow.

V3 uses the question text as input to its question-aware Cross-Encoder. Hard negatives
are selected only from human-graded training answers with low scores and high MiniLM
similarity within their question group. They receive bounded extra loss weight;
their original scores are retained. Validation and test are not reweighted, and no
synthetic answers are added.

## Attribution

If you use this dataset, cite [Mohler, Bunescu, and Mihalcea (2011), *Learning to Grade Short Answer Questions using Semantic Similarity Measures and Dependency Graph Alignments*](https://aclanthology.org/P11-1076/) and reference the [Hugging Face dataset page](https://huggingface.co/datasets/nkazi/MohlerASAG) for this distributed version.
