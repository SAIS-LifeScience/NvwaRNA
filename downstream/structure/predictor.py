import torch
import torch.nn as nn

from structure.resnet import renet_b16


class SSCNNPredictor(nn.Module):
    def __init__(self, args, extractor, config, tokenizer, is_freeze=False):
        super(SSCNNPredictor, self).__init__()
        self.extractor = extractor
        self.config = config
        self.tokenizer = tokenizer
        self.cnn = renet_b16(myChannels=config.hidden_size, bbn=16)
        self.args = args

        self.is_freeze = is_freeze
        if is_freeze:
            for param in self.extractor.parameters():
                param.detach_()
            self.extractor.eval()

    def forward(self, data_dict):
        input_ids, attention_mask = data_dict['input_ids'], data_dict['attention_mask']
        if self.is_freeze:
            with torch.no_grad():
                output = self.extractor(input_ids=input_ids, attention_mask=attention_mask)
        else:
            output = self.extractor(input_ids=input_ids, attention_mask=attention_mask)

        hidden_states = output.last_hidden_state

        weight_mask = data_dict['weight_mask']

        assert attention_mask.shape == weight_mask.shape
        hidden_states = hidden_states * weight_mask.unsqueeze(2)

        matrix = torch.einsum('ijk,ilk->ijlk', hidden_states, hidden_states)
        matrix = matrix.permute(0, 3, 1, 2)

        x = self.cnn(matrix)
        x = x.squeeze(-1)
        return x
