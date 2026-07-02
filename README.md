# Communication-Efficient Secure Aggregation for Edge Devices

## Overview

This project implements a Federated Learning framework with Secure Aggregation and Vector Quantization to reduce communication overhead while preserving data privacy on edge devices.

The system trains a global CNN model on the MNIST dataset without sharing raw user data between clients and the server.

---

## Features

- Federated Learning
- CNN Model for MNIST Classification
- Multiple Client Training
- Federated Averaging (FedAvg)
- Secure Aggregation (Prototype)
- Vector Quantization (Prototype)
- Accuracy Evaluation
- Accuracy Visualization

---

## Technologies Used

- Python
- PyTorch
- NumPy
- Matplotlib
- Scikit-learn

---

## Project Structure

```
Communication-Efficient-Secure-Aggregation/
│
├── aggregation/
├── client/
├── datasets/
├── evaluation/
├── models/
├── quantization/
├── results/
├── server/
├── utils/
├── visualization/
├── config.py
├── main.py
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Devendra-0355/communication-efficient-secure-aggregation-for-edge-devices.git
```

Move into the project folder:

```bash
cd communication-efficient-secure-aggregation-for-edge-devices
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## Run the Project

```bash
python main.py
```

---

## Experimental Results

Example Accuracy:

| Communication Round | Accuracy |
|--------------------:|---------:|
| Round 1 | ~76–79% |
| Round 2 | ~88–89% |
| Round 3 | ~90–92% |

---

## Future Improvements

- Pairwise Secure Aggregation
- Advanced Vector Quantization
- Communication Cost Analysis
- Compression Ratio Evaluation
- Support for Additional Datasets

---

## Author

**Devendra Naidu**

GitHub: https://github.com/Devendra-0355
