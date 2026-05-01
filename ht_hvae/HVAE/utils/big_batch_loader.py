import torch

def make_big_batch(loader, num_minibatches=50, device=None):
    """
    Concatenates `num_minibatches` tuple-batches from `loader`.
    Assumes loader returns a tuple/list of tensors (e.g., (x, mask, y)).
    """
    it = iter(loader)
    batch_list = []

    # 1. Collect batches and move to device
    for _ in range(num_minibatches):
        try:
            b = next(it)
        except StopIteration:
            break
        
        # Move tuple elements to device if they are tensors
        if device is not None:
            b = [(x.to(device) if torch.is_tensor(x) else x) for x in b]
            
        batch_list.append(b)

    if not batch_list:
        return None

    # 2. Transpose and Concatenate
    # zip(*batch_list) groups the 1st elements, then 2nd elements, etc.
    big_batch = []
    
    for items in zip(*batch_list):
        if torch.is_tensor(items[0]):
            # Concatenate along batch dim (0)
            big_batch.append(torch.cat(items, dim=0))
        else:
            # Just flatten into a list if not tensors
            big_batch.append(list(items))

    return big_batch