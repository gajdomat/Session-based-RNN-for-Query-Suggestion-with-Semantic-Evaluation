# SESSION-BASED RNN FOR QUERY SUGGESTION WITH SEMANTIC EVALUATION

## Description
This repository contains the implementation of a session-based query suggestion model developed as a semestral project for the NI-MVI course.
The project focuses on predicting a user’s next query by modeling sequential search behavior and evaluating both ranking quality and semantic relevance of suggested results.

## Task: Personalized Query Suggestion

Develop a model for next query prediction—anticipating what a user might search for next based on their historical queries. Each query can be treated as an interaction item, allowing traditional recommender approaches to generate personalized query suggestions. Alternatively, explore methods like clustering, autoencoders, or LLMs to produce semantically similar, explorative query lists that align with user interests. Optionally, extend your solution to partial query completion, using a prefix-based search index built from past queries and item descriptions to suggest completions in real time. Use the AOL4PS dataset, which includes anonymized users, search queries, and associated item descriptions. Evaluate model quality with ranking metrics such as Recall@K, MRR@K, and nDCG@K, but account for semantic equivalence between queries (e.g., “cat food” ≈ “food for cats”) by leveraging text embeddings and cosine similarity for fuzzy evaluation. The focus is on generating contextually relevant, semantically coherent query suggestions that improve user exploration and engagement.

## Approach

This work proposes a hierarchical GRU-based architecture for session-aware query suggestion:
- A query-level GRU encodes individual queries into dense vector representations.
- A session-level GRU captures temporal dependencies across queries within a session.
- The model is trained using a pairwise ranking loss, encouraging higher similarity between the session representation and the clicked (positive) document compared to negative candidates.
- Candidate documents are ranked using dot-product similarity in the learned embedding space.

## Evaluation Metrics
The model is evaluated using both traditional ranking metrics and a semantic relevance metric:
- Recall@5
- Mean Reciprocal Rank (MRR@5)
- Normalized Discounted Cumulative Gain (nDCG@5)
- On-Topic Rate (OTR@5) — a semantic metric computed using a large language model as an automatic relevance judge, measuring whether suggested documents are topically aligned with the user query.

## Data

- The model is evaluated on the AOL4PS dataset acquire from [AOL4PS](https://www.scidb.cn/en/detail?dataSetId=5246eba9ec8d4519aa4f0d8f9f092d4b)
- The dataset contains 3 files

- [ ] data: Real query log data that is based on real users for 3 months.
- [ ] AnonID - an anonymous user ID number.
- [ ] QueryIndex - the index of query issued by the user
- [ ] QueryTime - the time at which the query was submitted for search.
- [ ] SessionNo - the number of sessions
- [ ] DataType - 0,1,2,3 representes historical data,train data, valid data, test data respectively
- [ ] DocIndex - the index of document clicked by the user
- [ ] CandiList - the candidate document list for query issued by user
- [ ] ClickPos - the position of clicked document in candidate document list
- [ ] query: The content and index of query.
- [ ] Query - the content of query issued by the user
- [ ] QueryIndex - the index of query
- [ ] doc: The content and index of document.
- [ ] Url - the url of document clicked by the user
- [ ] DocIndex - the index of document
- [ ] Title - the title of Url

- The following adjustments are made to create dataset including all informations
```
df_data["Query"] = df_data["QueryIndex"].map(df_query.set_index("QueryIndex")["Query"])
df_data["Url"] = df_data["DocIndex"].map(df_doc.set_index("DocIndex")["Url"])
df_data["Title"] = df_data["DocIndex"].map(df_doc.set_index("DocIndex")["Title"])
```

## Model

- Architecture: Hierarchical GRU (query-level + session-level)
- Embedding Layer: Shared word embeddings with padding support
- Training Objective: Pairwise margin-based ranking loss
- Optimization: Adam optimizer
- Frameworks: PyTorch, Hugging Face Transformers (for semantic evaluation)

## Reproducibility

The repository includes fully executable code for:
- Model training
- Ranking evaluation
- Semantic evaluation using LLMs
All experiments can be reproduced by running the provided scripts.

## Repository Structure

The repository is organized as follows:

- **report.pdf**: Contains the complete report with sections on methodology, dataset description, experiments, evaluation metrics, discussion, and conclusions.  
- **model/rnn_full.py**: Python script that implements the hierarchical GRU model for session-based query suggestion, including training loops, evaluation metrics (Recall@K, MRR@K, nDCG@K, OTR@K), and semantic evaluation using a large language model.  
- **README.md**: Provides project description, data information, usage instructions, and repository structure.


