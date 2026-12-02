import torch.utils.data as Data
import torch


class pTCRDataSet(Data.Dataset):
    def __init__(self, pep_inputs, hla_inputs, tcr_inputs, labels, pep_extra, hla_extra):
        super(pTCRDataSet, self).__init__()
        self.pep_inputs = pep_inputs
        self.hla_inputs = hla_inputs
        self.tcr_inputs = tcr_inputs
        self.pep_extra = pep_extra
        self.hla_extra = hla_extra
        self.labels = labels
        self.is_extra = len(pep_extra) > 0 

    def __len__(self):
        return self.pep_inputs.shape[0]

    def __getitem__(self, idx):
        if self.is_extra:
            return self.pep_inputs[idx], self.hla_inputs[idx], self.tcr_inputs[idx], self.labels[idx], self.pep_extra[idx], self.hla_extra[idx]
        return self.pep_inputs[idx], self.hla_inputs[idx], self.tcr_inputs[idx], self.labels[idx], torch.Tensor([]), torch.Tensor([])
    
    
class pMHC_EL_DataSet(Data.Dataset):
    def __init__(self, pep_inputs, hla_inputs, labels, pep_extra, hla_extra):
        super(pMHC_EL_DataSet, self).__init__()
        self.pep_inputs = pep_inputs
        self.hla_inputs = hla_inputs
        self.labels = labels
        self.pep_extra = pep_extra
        self.hla_extra = hla_extra
        self.is_extra = len(pep_extra) > 0 

    def __len__(self):
        return self.pep_inputs.shape[0]

    def __getitem__(self, idx):
        if self.is_extra:
            return self.pep_inputs[idx], self.hla_inputs[idx], self.labels[idx], self.pep_extra[idx], self.hla_extra[idx]
        return self.pep_inputs[idx], self.hla_inputs[idx], self.labels[idx], torch.Tensor([]), torch.Tensor([])
    

class pMHC_BA_DataSet(pMHC_EL_DataSet):
    def __init__(self, pep_inputs, hla_inputs, labels, pep_extra, hla_extra):
        super().__init__(pep_inputs, hla_inputs, labels, pep_extra, hla_extra)
