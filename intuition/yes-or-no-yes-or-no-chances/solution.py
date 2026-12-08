import numpy as np

def chance_yes(score):
    # score: one number, positive leans yes, negative leans no
    # return the chance of yes
    # print(score)
    # score = max(score, -5) 
    # score = min(score, 5)

    # chance = (score + 5) / 10
    # print("chance: ", chance)
    chance = 1 / (1 + np.exp(-score))
    return chance
