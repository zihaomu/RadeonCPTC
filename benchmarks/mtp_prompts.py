"""Deterministic synthetic long-context tasks for Qwen4, indexed by family and seed."""
import random
import re

import run_mtp as client


def task_for(case):
    typ, index = re.fullmatch(r'(zh|en|find|code)([0-9]+)', case).groups()
    i = int(index)
    rng = random.Random('brief:'+case)
    keys = rng.sample(['Quartz','Dahlia','Oriel','Willow','Cosmos','Maple',
                       'Haven','Ridge','Copper','Dune','Amber','Muse'], 4)
    name = f'{keys[0]}-{i+7}'
    loc = rng.sample(['pier','station','museum','university','arcade','tower','port','library'],4)
    x,y,z = rng.sample(range(60,120),3)
    h = rng.randrange(4,10)
    if typ == 'zh':
        subject = ['图书修复','设备回收','山地测绘','馆藏搬迁','档案复核','展品巡检'][i%6]
        docs = [f'{subject}项目 {name} 年度目标为 {x+y+z} 件。原计划不含雨季停工。',
                f'{name} 第一组完成 {x} 件，已复核，物资仍在仓库。',
                f'{name} 第二组完成 {y} 件，全部合格，运输延期。',
                f'{name} 剩余工作由 {keys[1]} 队接管。先清点物资，再协调运输。']
        ask = (f'请只根据 {name} 的四份记录，写一段约 130 个汉字的中文交接说明。'
               '列出年度目标、两组各自实际完成数、计算尚未完成的件数。写明接管队名、'
               '当前风险和下步工作的先后顺序，并解释为何这样安排。各数量均用阿拉伯数字。')
        expected = [x+y+z,x,y,z,keys[1]]
    elif typ == 'en':
        docs = [f'{name} started at the {loc[0]} after a storm blocked access. Risk owner: {keys[1]}.',
                f'The {name} team relocated to the {loc[1]}. They recovered the books but lost the scanner.',
                f'{name} now has {x} sealed crates awaiting verification. The old deadline was withdrawn.',
                f'The {name} board set a new deadline of June {h}. {keys[2]} must sign off before reopening.']
        ask = (f'Using only the four {name} updates, write a handover memo of about 100 words in English. '
               'Name both sites, explain the disruption and recovery, identify the risk owner, state the pending '
               'crate count, the revised deadline (June D) and the signatory. Explain the next two priorities. Use digits.')
        expected = [*loc[:2],keys[1],x,'June '+str(h),keys[2]]
    elif typ == 'find':
        docs = [f'Order {name} links exclusively to lot AX{x}. Return window closed.',
                f'Lot AX{x} travels on vessel {keys[1]}. The inspection seal was missing.',
                f'Vessel {keys[1]} filed signed report RP{y} for the missing seal. Hold all deliveries.',
                f'Report RP{y} assigned to {keys[2]}. Request a new seal from the {loc[2]} before release.']
        ask = (f'Reconstruct the chain starting at order {name} in about 100 words. Give the exact lot ID, '
               'vessel, report ID, responsible person and replacement site. For each link explain the evidence. '
               'Explain the hold and what must happen to release the shipment. Do not invent dates.')
        expected = [f'AX{x}',keys[1],f'RP{y}',keys[2],loc[2]]
    else:
        docs = [f'# {name} configuration\nLIMIT = {x}\nSTEP = {h}',
                f'# {name} data\njobs = [{x-1}, {x}, {x+h}, {x+2*h}]',
                f'# {name} implementation\ndef total(xs):\n    return sum(v + STEP for v in xs if v > LIMIT)',
                f'# {name} requirement: include values equal to LIMIT. The failing test is total(jobs).']
        ask = (f'Review only the four Python excerpts tagged {name}. In about 100 words explain why the test '
               'fails, list LIMIT and STEP, give the current and corrected integer results, show a one-line '
               'patch with >= and propose two boundary tests. Use digits for all results.')
        expected = [x,h,2*x+5*h,3*x+6*h,'>=']
    return dict(case=case, family=typ, index=i, docs=docs, question=ask, require=list(map(str,expected)))


def score(text, task):
    clean = ' '.join(text.casefold().split())
    def contains(value):
        v = value.casefold()
        if v.isdecimal():
            return bool(re.search(r'(?<![0-9])'+v+r'(?![0-9])',clean))
        return v in clean
    return [v for v in task['require'] if not contains(v)]


def bank(origin, model, case):
    rng = random.Random('records:'+case)
    records = []
    for j in range(480):
        obj = rng.choice(('bridge','greenhouse','park','lighthouse','cottage','shed','gallery','barn'))
        verb = rng.choice(('surveyed','measured','visited','repainted','closed','opened','assessed'))
        day = rng.randint(1,28)
        if case.startswith('zh'):
            records.append(f'\n档案 {j+70}，{day} 日。检查小组完成第 {rng.randrange(512)} 区的例行抽查。'
                           f'{rng.choice(("屋顶","地面","管道","标牌","护栏"))}状态{rng.choice(("待确认","正常","需要复查"))}。'
                           f'第 {j%20} 队将另行上报进度。\n')
        elif case.startswith('code'):
            records.append(f'\n# snapshot of unrelated service svc_{j}\ndef update_{j}(batch):\n'
                           f'    return [item * {day} for item in batch if item % {j+2} != 0]\n')
        else:
            records.append(f'\nField note {j+700} on May {day}. A crew {verb} the {obj} in sector {rng.randrange(512)}. '
                           f'The next visit is scheduled in {day} days. File separately in regional records.\n')
    tokens = client.encode(origin,model,'<|im_end|>'.join(records))
    parts = [[]]
    for t in tokens:
        if t == 248046:
            parts.append([])
        else:
            parts[-1].append(t)
    if len(parts)!=len(records) or not all(parts):
        raise ValueError('unexpected Qwen4 segment delimiter')
    return parts


def prompt(origin,model,case,n):
    task = task_for(case)
    rng = random.Random('placement:'+case)
    encode = lambda t: client.encode(origin,model,t)
    first = encode('<|im_start|>system\nUse only supplied evidence. Answer directly.<|im_end|>\n<|im_start|>user\n')
    last = encode('\n'+task['question']+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n')
    parts = bank(origin,model,case)
    order = list(range(4))
    rng.shuffle(order)
    anchors = [int((i+rng.uniform(.1,.9))*n/4) for i in range(4)]
    task.update(order=order, offsets=anchors)
    ids = first[:]
    def fill(end):
        if end<len(ids):
            raise ValueError('insufficient context')
        while len(ids)<end:
            ids.extend(rng.choice(parts)[:end-len(ids)])
    for idx,offset in zip(order,anchors):
        fill(offset)
        ids.extend(encode('\n\n'+task['docs'][idx]+'\n\n'))
    fill(n-len(last))
    return ids+last,task
