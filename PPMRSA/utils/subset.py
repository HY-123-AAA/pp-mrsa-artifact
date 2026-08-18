from torch.utils.data import Subset
class CustomSubset(Subset):
    '''A custom subset class with customizable data transformation'''
    def __init__(self, dataset, indices, subset_transform=None):
        super().__init__(dataset, indices)
        self.subset_transform = subset_transform

    def __getitem__(self, idx):

        item = self.dataset[self.indices[idx]]

        if isinstance(item, dict):
            if self.subset_transform and "image" in item:
                item = dict(item)
                item["image"] = self.subset_transform(item["image"])
            return item

        x, y = item
        
        if self.subset_transform:
            x = self.subset_transform(x)
      
        return x, y   

    def __len__(self):
        return len(self.indices)

# Compatibility fix for newer PyTorch:
# CustomSubset overrides __getitem__, so it must also provide __getitems__.
def _custom_subset_getitems(self, indices):
    return [self.__getitem__(idx) for idx in indices]

CustomSubset.__getitems__ = _custom_subset_getitems
