import torch
import numpy as np

vocab = {'C': 1, 'W': 2, 'V': 3, 'A': 4, 'H': 5, 'T': 6, 'E': 7, 'K': 8, 'N': 9, 'P': 10, 'I': 11, 'L': 12, 'S': 13, 'D': 14, 'G': 15, 'Q': 16, 'R': 17, 'Y': 18, 'F': 19, 'M': 20, '-': 0}
vocab_size = len(vocab)
BLOSUM50_MATRIX = np.array([
    [5, -2, -1, -2, -1, -3, 0, -2, -1, -2, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
    [-2, 7, -1, -2, -4, 1, -1, -3, 0, -4, -3, 3, -2, -2, -3, -1, -1, -3, -1, -3],
    [-1, -1, 7, 2, -2, 0, 0, 0, 1, -3, -4, 0, -2, -4, -2, 1, 0, -4, -2, -3],
    [-2, -2, 2, 8, -4, 0, 2, -1, -1, -4, -4, -1, -4, -5, -1, 0, -1, -5, -3, -4],
    [-1, -4, -2, -4, 11, -3, -4, -3, -4, -5, -5, -3, -5, -4, -3, -1, -1, -4, -4, -1],
    [-3, 1, 0, 0, -3, 7, -1, -2, 1, -2, -1, 2, 0, -3, -2, 0, -1, -1, -1, -2],
    [0, -1, 0, 2, -4, -1, 7, -2, -1, -4, -3, 0, -2, -4, -1, 0, -1, -4, -3, -3],
    [-2, -3, 0, -1, -3, -2, -2, 5, -2, -3, -3, -2, -3, -3, -2, 0, -2, -3, -3, -4],
    [-1, 0, 1, -1, -4, 1, -1, -2, 5, -3, -2, 1, 0, -3, -1, 0, -1, -3, -2, -3],
    [-2, -4, -3, -4, -5, -2, -4, -3, -3, 5, 2, -3, 2, 0, -3, -3, -2, -2, 1, 4],
    [-1, -3, -4, -4, -5, -1, -3, -3, -2, 2, 5, -2, 3, 1, -4, -3, -2, -2, 0, 1],
    [-1, 3, 0, -1, -3, 2, 0, -2, 1, -3, -2, 6, -2, -4, -1, 0, -1, -3, -2, -3],
    [-1, -2, -2, -4, -5, 0, -2, -3, 0, 2, 3, -2, 7, 0, -4, -2, -1, -1, 1, 2],
    [-2, -2, -4, -5, -4, -3, -4, -3, -3, 0, 1, -4, 0, 8, -3, -2, -2, 4, 4, 0],
    [-1, -3, -2, -1, -3, -2, -1, -2, -1, -3, -4, -1, -4, -3, 9, -1, -1, -3, -3, -3],
    [1, -1, 1, 0, -1, 0, 0, 0, 0, -3, -3, 0, -2, -2, -1, 5, 2, -4, -2, -1],
    [0, -1, 0, -1, -1, -1, -1, -2, -1, -2, -2, -1, -1, -2, -1, 2, 5, -3, -2, 0],
    [-3, -3, -4, -5, -4, -1, -4, -3, -3, -2, -2, -3, -1, 4, -3, -4, -3, 15, 2, -1],
    [-2, -1, -2, -3, -4, -1, -3, -3, -2, 1, 0, -2, 1, 4, -3, -2, -2, 2, 8, 0],
    [0, -3, -3, -4, -1, -2, -3, -4, -3, 4, 1, -3, 2, 0, -3, -1, 0, -1, 0, 5],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
])

def bolossum_encoding(seq, matrix):
    # List of 20 standard amino acids.
    amino_acids = "ARNDCQEGHILKMFPSTWYV-"
    # Mapping from amino acids to indices
    amino_acid_to_index = {aa: i for i, aa in enumerate(amino_acids)}
    # Length of the protein sequence
    seq_len = len(seq)
    # Initialize an empty one-hot encoded matrix
    encoded_seq = np.full((seq_len, 20), -1)
    # Encode the protein sequence
    for i, aa in enumerate(seq):
        if aa in amino_acids:
            encoded_seq[i] = matrix[amino_acid_to_index[aa]]

    return encoded_seq

def atchley_factor_encoding(seq):
    atchley_factors = {
        'A': [-0.591, -1.302, -0.733, 1.570, -0.146],
        'C': [-1.343, 0.465, -0.862, -1.020, -0.255],
        'D': [1.050, 0.302, -3.656, -0.259, -3.242],
        'E': [1.357, -1.453, 1.477, 0.113, -0.837],
        'F': [-1.006, -0.590, 1.891, -0.397, 0.412],
        'G': [-0.384, 1.652, 1.330, 1.045, 2.064],
        'H': [0.336, -0.417, -1.673, -1.474, -0.078],
        'I': [-1.239, -0.547, 2.131, 0.393, 0.816],
        'K': [1.831, -0.561, 0.533, -0.277, 1.648],
        'L': [-1.019, -0.987, -1.505, 1.266, -0.912],
        'M': [-0.663, -1.524, 2.219, -1.005, 1.212],
        'N': [0.945, 0.828, 1.299, -0.169, 0.933],
        'P': [0.189, 2.081, -1.628, 0.421, -1.392],
        'Q': [0.931, -0.179, -3.005, -0.503, -1.853],
        'R': [1.538, -0.055, 1.502, 0.440, 2.897],
        'S': [-0.228, 1.399, -4.760, 0.670, -2.647],
        'T': [-0.032, 0.326, 2.213, 0.908, 1.313],
        'V': [-1.337, -0.279, -0.544, 1.242, -1.262],
        'W': [-0.595, 0.009, 0.672, -2.128, -0.184],
        'Y': [0.260, 0.830, 3.097, -0.838, 1.512], 
        '-': [0., 0., 0., 0., 0.]
    }

    # List of amino acids
    amino_acids = list(atchley_factors.keys())
    # Mapping from amino acids to indices
    amino_acid_to_index = {aa: i for i, aa in enumerate(amino_acids)}
    # Length of the protein sequence
    seq_len = len(seq)
    # Number of Atchley factors
    num_factors = len(atchley_factors[amino_acids[0]])
    # Initialize an empty matrix to store the encoded sequence
    encoded_seq = np.zeros((seq_len, num_factors))
    # Encode the protein sequence
    for i, aa in enumerate(seq):
        if aa in amino_acids:
            encoded_seq[i] = atchley_factors[aa]

    return encoded_seq


def make_pMHC_EL_data(data, pep_max_len, hla_max_len, encodings='d'):
    pep_inputs, hla_inputs, labels = [], [], []
    pep_extra_list, hla_extra_list = [], []
    
    for pep, hla, label in zip(data.Peptide, data.HLA_sequence, data.Label):
        if len(pep) > pep_max_len:
            continue
        pep_padded = pep.ljust(pep_max_len, '-')
        hla_padded = hla.ljust(hla_max_len, '-')
        
        # Default vocab encoding
        pep_input = [vocab[aa] for aa in pep_padded]
        hla_input = [vocab[aa] for aa in hla_padded]
        pep_inputs.append(pep_input)
        hla_inputs.append(hla_input)
        labels.append(label)
        
        # Additional encodings
        pep_encodings = []
        hla_encodings = []
        if 'b' in encodings:
            pep_enc = bolossum_encoding(pep_padded, BLOSUM50_MATRIX)
            hla_enc = bolossum_encoding(hla_padded, BLOSUM50_MATRIX)
            pep_encodings.append(pep_enc)
            hla_encodings.append(hla_enc)
        if 'a' in encodings:
            pep_enc = atchley_factor_encoding(pep_padded)
            hla_enc = atchley_factor_encoding(hla_padded)
            pep_encodings.append(pep_enc)
            hla_encodings.append(hla_enc)
        
        # Concatenate if multiple encodings
        if pep_encodings:
            combined_pep = np.concatenate(pep_encodings, axis=1)
            combined_hla = np.concatenate(hla_encodings, axis=1)
            pep_extra_list.append(combined_pep)
            hla_extra_list.append(combined_hla)
    
    # Convert to tensors
    pep_inputs = torch.LongTensor(pep_inputs)
    hla_inputs = torch.LongTensor(hla_inputs)
    labels = torch.LongTensor(labels)
    
    pep_extra = []
    hla_extra = []
    if pep_extra_list:
        pep_extra = torch.FloatTensor(np.stack(pep_extra_list))
        hla_extra = torch.FloatTensor(np.stack(hla_extra_list))
    
    return pep_inputs, hla_inputs, labels, pep_extra, hla_extra

def make_pMHC_BA_data(data, pep_max_len, hla_max_len, encodings='d'):
    pep_inputs, hla_inputs, labels = [], [], []
    pep_extra_list, hla_extra_list = [], []
    
    for pep, hla, label in zip(data.Peptide, data.HLA_sequence, data.BA):
        if len(pep) > pep_max_len:
            continue
        if hla == 'Sequence_Not_Found':
            continue
        pep_padded = pep.ljust(pep_max_len, '-')
        hla_padded = hla.ljust(hla_max_len, '-')
        
        # Default vocab encoding
        pep_input = [vocab[aa] for aa in pep_padded]
        hla_input = [vocab[aa] for aa in hla_padded]
        pep_inputs.append(pep_input)
        hla_inputs.append(hla_input)
        labels.append(float(label))
        
        # Additional encodings
        pep_encodings = []
        hla_encodings = []
        if 'b' in encodings:
            pep_enc = bolossum_encoding(pep_padded, BLOSUM50_MATRIX)
            hla_enc = bolossum_encoding(hla_padded, BLOSUM50_MATRIX)
            pep_encodings.append(pep_enc)
            hla_encodings.append(hla_enc)
        if 'a' in encodings:
            pep_enc = atchley_factor_encoding(pep_padded)
            hla_enc = atchley_factor_encoding(hla_padded)
            pep_encodings.append(pep_enc)
            hla_encodings.append(hla_enc)
        
        # Concatenate if multiple encodings
        if pep_encodings:
            combined_pep = np.concatenate(pep_encodings, axis=1)
            combined_hla = np.concatenate(hla_encodings, axis=1)
            pep_extra_list.append(combined_pep)
            hla_extra_list.append(combined_hla)
    
    # Convert to tensors
    pep_inputs = torch.LongTensor(pep_inputs)
    hla_inputs = torch.LongTensor(hla_inputs)
    labels = torch.FloatTensor(labels)
    
    pep_extra = []
    hla_extra = []
    if pep_extra_list:
        pep_extra = torch.FloatTensor(np.stack(pep_extra_list))
        hla_extra = torch.FloatTensor(np.stack(hla_extra_list))
    
    return pep_inputs, hla_inputs, labels, pep_extra, hla_extra

def make_pMHC_multitask_data(eldata, badata, pep_max_len, hla_max_len, encodings='d'):
    el_pep_inputs, el_hla_inputs, el_labels, el_pep_extra, el_hla_extra = make_pMHC_EL_data(
        eldata, pep_max_len, hla_max_len, encodings
    )
    ba_pep_inputs, ba_hla_inputs, ba_labels, ba_pep_extra, ba_hla_extra = make_pMHC_BA_data(
        badata, pep_max_len, hla_max_len, encodings
    )
    el_data = (el_pep_inputs, el_hla_inputs, el_labels, el_pep_extra, el_hla_extra)
    ba_data = (ba_pep_inputs, ba_hla_inputs, ba_labels, ba_pep_extra, ba_hla_extra)
    return el_data, ba_data

def make_pTCR_data(data, pep_max_len, hla_max_len, tcr_max_len, encodings='d'):
    pep_inputs, hla_inputs, tcr_inputs, labels = [], [], [], []
    pep_extra_list, hla_extra_list = [], []
    num = 0
    for pep, hla, tcr, label in zip(data.Peptide, data.HLA_sequence, data.CDR3b, data.Label):
        pep, hla, tcr = pep.ljust(pep_max_len, '-'), hla.ljust(hla_max_len, '-'), tcr.ljust(tcr_max_len, '-')

        pep_input = [[vocab[n] for n in pep]]  # [[1, 2, 3, 4, 0], [1, 2, 3, 5, 0]]
        hla_input = [[vocab[n] for n in hla]]
        tcr_input = [[vocab[n] for n in tcr]]
        pep_inputs.extend(pep_input)
        hla_inputs.extend(hla_input)
        tcr_inputs.extend(tcr_input)
        labels.append(label)
        
        # Additional encodings
        pep_encodings = []
        hla_encodings = []
        if 'b' in encodings:
            pep_enc = bolossum_encoding(pep, BLOSUM50_MATRIX)
            hla_enc = bolossum_encoding(hla, BLOSUM50_MATRIX)
            pep_encodings.append(pep_enc)
            hla_encodings.append(hla_enc)
        if 'a' in encodings:
            pep_enc = atchley_factor_encoding(pep)
            hla_enc = atchley_factor_encoding(hla)
            pep_encodings.append(pep_enc)
            hla_encodings.append(hla_enc)
        
        # Concatenate if multiple encodings
        if pep_encodings:
            combined_pep = np.concatenate(pep_encodings, axis=1)
            combined_hla = np.concatenate(hla_encodings, axis=1)
            pep_extra_list.append(combined_pep)
            hla_extra_list.append(combined_hla)
        
        num = num + 1
    pep_extra = []
    hla_extra = []
    if pep_extra_list:
        pep_extra = torch.FloatTensor(np.stack(pep_extra_list))
        hla_extra = torch.FloatTensor(np.stack(hla_extra_list))
        
    return torch.LongTensor(pep_inputs), torch.LongTensor(hla_inputs), torch.LongTensor(tcr_inputs), torch.LongTensor(labels), pep_extra, hla_extra
