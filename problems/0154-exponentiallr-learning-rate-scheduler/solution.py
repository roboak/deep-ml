class ExponentialLRScheduler:
    def __init__(self, initial_lr, gamma):
        # Initialize initial_lr and gamma
        self.lr = initial_lr
        self.gamma = gamma
        

    def get_lr(self, epoch):
        # Calculate and return the learning rate for the given epoch
        self.lr* self.gamma**epoch
        return self.lr* self.gamma**epoch