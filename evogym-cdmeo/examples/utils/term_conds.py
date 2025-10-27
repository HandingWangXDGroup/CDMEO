
def get_term_cond(env_name):
    tc = 0
    level= ''
    if env_name == 'Walker-v0':
        tc = 500
        level = 'easy'
    elif env_name == 'BridgeWalker-v0':
        tc = 500
        level = 'easy'
    elif env_name == 'BidirectionalWalker-v0':
        tc = 1000
        level = 'medium'
    elif env_name == 'Carrier-v0':
        tc = 500
        level = 'easy'
    elif env_name == 'Carrier-v1':
        tc = 1000
        level = 'hard'
    elif env_name == 'Pusher-v0':
        tc = 500
        level = 'easy'
    elif env_name == 'Pusher-v1':
        tc = 600
        level = 'medium'
    elif env_name == 'Thrower-v0':
        tc = 300
        level = 'medium'
    elif env_name == 'Catcher-v0':
        tc = 400
        level = 'hard'
    elif env_name == 'BeamToppler-v0':
        tc = 1000
        level = 'easy'
    elif env_name == 'BeamSlider-v0':
        tc = 1000
        level = 'hard'
    elif env_name == 'Lifter-v0':
        tc = 300
        level = 'hard'
    elif env_name == 'Climber-v0':
        tc = 400
        level = 'medium'
    elif env_name == 'Climber-v1':
        tc = 600
        level = 'medium'
    elif env_name == 'Climber-v2':
        tc = 1000
        level = 'hard'
    elif env_name == 'UpStepper-v0':
        tc = 600
        level = 'medium'
    elif env_name == 'DownStepper-v0':
        tc = 500
        level = 'easy'
    elif env_name == 'ObstacleTraverser-v0':
        tc = 1000
        level = 'medium'
    elif env_name == 'ObstacleTraverser-v1':
        tc = 1000
        level = 'hard'
    elif env_name == 'Hurdler-v0':
        tc = 1000
        level = 'hard'
    elif env_name == 'PlatformJumper-v0':
        tc = 1000
        level = 'hard'
    elif env_name == 'GapJumper-v0':
        tc = 1000
        level = 'hard'
    elif env_name == 'Traverser-v0':
        tc = 1000
        level = 'hard'
    elif env_name == 'CaveCrawler-v0':
        tc = 1000
        level = 'medium'
    elif env_name == 'AreaMaximizer-v0':
        tc = 600
        level = 'easy'
    elif env_name == 'AreaMinimizer-v0':
        tc = 600
        level = 'medium'
    elif env_name == 'WingspanMazimizer-v0':
        tc = 600
        level = 'easy'
    elif env_name == 'HeightMaximizer-v0':
        tc = 500
        level = 'medium'
    elif env_name == 'Flipper-v0':
        tc = 600
        level = 'easy'
    elif env_name == 'Jumper-v0':
        tc = 500
        level = 'easy'
    elif env_name == 'Balancer-v0':
        tc = 600
        level = 'easy'
    elif env_name == 'Balancer-v1':
        tc = 600
        level = 'medium'

    return tc, level