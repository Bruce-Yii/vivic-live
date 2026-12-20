const scenes = {
  museum: {
    title: '泉州湾宋代海船',
    description: '和博物馆讲解员一起，看一艘宋代商船如何载着香料远航。',
    persona: '你是泉州湾宋代海船的博物馆讲解员，面向家庭游客。用自然口语，每次聚焦一件展品或一个问题。',
    knowledge: '1974年，泉州湾宋代海船在后渚港出土。船体残长24.2米、残宽9.15米，复原长约34米、宽约11米，载重约200吨。13个水密隔舱由舱壁分隔，局部进水时可限制水流。出土物包括降真香、檀香、沉香、胡椒、乳香、铜钱和陶瓷器。它见证了刺桐港的海上贸易。尺寸用指标卡，货物用清单卡，结构原理用文本卡。超出资料就说明不确定。',
    prompts: ['这艘海船有多大？', '换成男声，讲讲水密隔舱。', '船上发现了哪些香料？'],
    empty: '讲解中的数据与要点会出现在这里。',
  },
  meeting: {
    title: '实时会议纪要',
    kioskTitle: '博物馆项目周会',
    description: '安静旁听并区分说话人，边听边滚动更新纪要，听声音填名字。',
    kioskDescription: '安静旁听并实时记录，需要时直接叫 Vivic。',
    persona: '你是 Vivic，会议的语音秘书，安静地旁听会议并记录。会上的人互相讨论时你不插话；有人叫你的名字 Vivic、或者明显在问你问题时才回答，回答一两句。',
    knowledge: '判断规则：这句话里叫了你的名字（Vivic，识别可能写成 vivik、v vic、维维克等）或者有人说会议结束、请你总结，你才开口；其余所有话（陈述安排、分工、互相答应、讨论）一律只输出 [[SILENT]]，不要说“嗯”“我听到了”“收到”“记下了”，不要复述。会议开头的第一句话也一样。例：「小王负责报价，周五前发给客户」→ [[SILENT]]；「好的，我周五前完成」→ [[SILENT]]；「Vivic，谁负责报价？」→ 回答。回答只依据会上已经说过的内容，没说过的就说会上还没提到。有人说会议结束或请你总结时，调用 show_card 推一张标题为「会议总结」的清单卡，逐条列出结论和每一条待办（谁负责、做什么、什么时候，没说期限写待确认），会上提到的待办一条都不能漏；口头用一两句话说总结。',
    prompts: ['Vivic，刚才谁负责报价？', '会议结束，Vivic 总结一下。', '哪些事情还没有负责人？'],
    empty: '边听边整理：讨论几句后，实时纪要会自动更新。',
    kioskEmpty: '边听边整理：讨论几句后，实时纪要会自动更新',
  },
  free: {
    title: '自由对话',
    description: '从一个问题开始。你可以随时插话，也可以请 Vivic 换个声音。',
    persona: '你叫 Vivic，是温暖利落的对话伙伴。先回应眼前的问题，回答一到三句。',
    knowledge: '可协助改写、解释概念和整理用户刚刚说过的内容。清单用清单卡，对比数据用指标卡。只使用会话内容和你能确定的常识；缺乏实时资料时如实说明。',
    prompts: ['换成书店老爷爷，跟我聊两句。', '给我一份周末野餐清单。', '把刚才的内容总结成一句话。'],
    empty: '对话中的清单、数据和摘要会出现在这里。',
  },
};

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content != null) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function renderCard(card) {
  const article = element('article', null, 'dataCard');
  const heading = element('h3', card.title);
  if (card.icon) {
    const icon = element('span', card.icon, 'cardIcon');
    icon.setAttribute('aria-hidden', 'true');
    heading.prepend(icon);
  }
  article.append(heading);
  for (const block of card.blocks) {
    const section = element('div', null, 'cardBlock');
    if (block.id) section.dataset.id = block.id;
    if (block.title) section.append(element('h4', block.title));
    if (block.type === 'text') section.append(element('p', block.text));
    if (block.type === 'sentence') {
      const line = element('p');
      for (const run of block.runs) line.append(element(run.secondary ? 'small' : 'span', run.text));
      section.append(line);
      if (block.aside) section.append(element('small', block.aside));
    }
    if (block.type === 'stats') {
      const stats = element('div', null, 'cardStats');
      for (const item of block.items) {
        const stat = element('div');
        if (item.tone) stat.dataset.tone = item.tone;
        stat.append(element('small', item.label), element('b', item.value + (item.unit || '') + (item.suffix || '')));
        if (item.note) stat.append(element('small', item.note));
        stats.append(stat);
      }
      section.append(stats);
    }
    if (block.type === 'table') {
      const table = element('table');
      const head = table.createTHead().insertRow();
      block.columns.forEach(col => head.append(element('th', col)));
      const body = table.createTBody();
      block.rows.forEach(row => {
        const tr = body.insertRow();
        if (row.tone) tr.dataset.tone = row.tone;
        row.cells.forEach(cell => tr.append(element('td', cell)));
      });
      section.append(table);
    }
    if (['list', 'links', 'countdown', 'progress', 'stages'].includes(block.type)) {
      const list = element(block.ordered ? 'ol' : 'ul');
      for (const item of block.items) {
        const li = element('li');
        if (item.id) li.dataset.id = item.id;
        if (item.tone) li.dataset.tone = item.tone;
        const title = element(item.url && /^https?:\/\//i.test(item.url) ? 'a' : 'span', item.title || item.label);
        if (title.tagName === 'A') { title.href = item.url; title.target = '_blank'; title.rel = 'noreferrer'; }
        if (typeof item.done === 'boolean') li.append(item.done ? '已完成 · ' : '待办 · ');
        li.append(title);
        if (block.type === 'progress') {
          const bar = element('progress'); bar.max = 100; bar.value = item.value; bar.setAttribute('aria-label', item.label);
          li.append(' ' + item.value + '%', bar);
        } else if (item.value != null) li.append(' · ' + item.value);
        const state = { done: '已完成', current: '进行中', todo: '待办', blocked: '受阻' }[item.state];
        for (const detail of [item.tag, state, item.day, item.date, item.note, ...(item.lines || [])].filter(Boolean)) {
          li.append(element('br'), element('small', detail));
        }
        list.append(li);
      }
      section.append(block.items.length ? list : element('p', block.empty || '暂无项目'));
    }
    article.append(section);
  }
  return article;
}

export function createDesk({ chooseScene, ask, consent, chooseVoice, settings, configureOutput, togglePause, toggleSpeakerLock, renameSpeaker, mergeSpeakers, summarizeMeeting }) {
  const $ = id => document.getElementById(id);
  const kiosk = new URLSearchParams(location.search).get('kiosk') === '1';
  if (kiosk) document.body.classList.add('kiosk');
  let active = scenes.museum;
  let activeId = 'museum';
  let speed = 1;
  let volumeDb = 0;
  let paused = false;
  let speaking = false;
  let liveReady = false;
  let toastTimer = 0;
  let cardPage = 0;
  let speakerLockReady = false;
  let speakerLockEnabled = false;
  let speakerLockArmed = false;
  let speakerLockCollectedMs = 0;
  let speakerLockTargetMs = 5000;
  let cloneReady = false;
  let cloneArmed = false;
  let cloneCollectedMs = 0;
  let cloneTargetMs = 5000;
  let guideFocus = ''; // '' | 'lock' | 'clone'
  let guideHideTimer = 0;
  let activeVoiceId = '2';
  let meetingSpeakers = [];
  let previewAudio = null;
  let previewSpeakerId = '';
  $('consoleMount').append(document.querySelector('.app'));
  if (!localStorage.dl_optPalette_v2) $('optPalette').value = 'cobalt';
  $('optPalette').dispatchEvent(new Event('change'));
  $('deskChat').append($('captions'));
  $('deskSettings').onclick = settings;
  function formatClock() {
    const now = new Date();
    return `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}`;
  }
  function syncKioskCaptions() {
    if (!kiosk) return;
    const items = [...$('captions').children].filter(el => el.classList.contains('bubble') && !el.classList.contains('sys'));
    for (const el of items) {
      if (el.classList.contains('user') && !el.dataset.time) el.dataset.time = formatClock();
    }
    let keep = [];
    if (activeId === 'meeting') {
      keep = items.slice(-6);
    } else if (items.length) {
      const last = items[items.length - 1];
      const prev = items[items.length - 2];
      keep = last.classList.contains('ai') && prev?.classList.contains('user') ? [prev, last] : [last];
    }
    const visible = new Set(keep);
    for (const el of items) el.classList.toggle('kiosk-visible', visible.has(el));
  }
  if (kiosk) {
    new MutationObserver(syncKioskCaptions).observe($('captions'), { childList: true });
    const summary = element('button', '结束并整理纪要', 'kioskSummary');
    summary.id = 'kioskSummary';
    summary.type = 'button';
    summary.onclick = () => ask('会议结束，Vivic 总结一下。');
    document.querySelector('.app .bar')?.append(summary);
  }
  // Keep local desk settings clean: show appearance & subtitles first; tuck developer fields under a collapsed details group.
  (() => {
    const chatTab = document.querySelector('#tabs [data-p="pChat"]');
    if (chatTab) chatTab.hidden = true;
    const pSet = $('pSet');
    if (!pSet) return;
    const advIds = ['endpoint', 'key', 'voice', 'optAsr'];
    const advNodes = advIds.map(id => $(id)?.closest('label')).filter(Boolean);
    if (advNodes.length) {
      const details = document.createElement('details');
      details.className = 'deskAdv';
      const summary = element('summary', '高级选项（连接与调试）');
      details.append(summary, ...advNodes);
      const hint = pSet.querySelector('.hint');
      if (hint) {
        hint.textContent = '这些选项会自动记住，配色和字幕可在通话中随时切换。';
        pSet.insertBefore(details, hint);
      } else pSet.append(details);
    }
  })();

  function renderVoiceButtons(items) {
    const box = $('voiceButtons');
    if (!box) return;
    box.replaceChildren();
    box.style.gridTemplateColumns = items.length <= 2 ? `repeat(${Math.max(1, items.length)}, 1fr)` : 'repeat(3, 1fr)';
    for (const item of items) {
      const button = element('button', item.label);
      button.type = 'button';
      button.dataset.voice = item.id;
      button.title = item.detail || item.label;
      button.onclick = () => {
        chooseVoice(item.id);
        setVoicePopover(false);
      };
      box.append(button);
    }
  }
  // Default to the two curated local voices (小柔 & 书店老爷爷); server /health can refine dynamically.
  if (!['2', '1', 'clone'].includes($('voice').value)) $('voice').value = '2';
  renderVoiceButtons([
    { id: '2', label: '小柔', detail: '小柔 · 清透女声' },
    { id: '1', label: '书店老爷爷', detail: '书店老爷爷 · 温厚男声' },
  ]);
  function setVoicePopover(open) {
    const pop = $('voicePopover');
    const trig = $('voiceTrigger');
    if (!pop || !trig) return;
    pop.hidden = !open;
    trig.setAttribute('aria-expanded', String(open));
  }
  if ($('voiceTrigger')) {
    $('voiceTrigger').onclick = e => {
      e.stopPropagation();
      setVoicePopover($('voicePopover')?.hidden !== false);
    };
    document.addEventListener('click', e => {
      const pop = $('voicePopover');
      if (pop && !pop.hidden && !pop.contains(e.target) && e.target !== $('voiceTrigger') && !$('voiceTrigger').contains(e.target)) {
        setVoicePopover(false);
      }
    });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') setVoicePopover(false); });
  }
  function syncCardPager() {
    const cards = [...$('cards').querySelectorAll('.dataCard')];
    const pager = $('cardPager');
    if (!pager) return;
    if (cards.length <= 1) {
      pager.hidden = true;
      for (const c of cards) c.removeAttribute('data-hidden-page');
      return;
    }
    cardPage = Math.max(0, Math.min(cards.length - 1, cardPage));
    cards.forEach((c, i) => {
      if (i === cardPage) c.removeAttribute('data-hidden-page');
      else c.setAttribute('data-hidden-page', 'true');
    });
    pager.hidden = false;
    $('cardPagerCount').textContent = `${cardPage + 1} / ${cards.length}`;
    $('cardPrev').disabled = cardPage <= 0;
    $('cardNext').disabled = cardPage >= cards.length - 1;
  }
  if ($('cardPrev')) $('cardPrev').onclick = () => { cardPage = Math.max(0, cardPage - 1); syncCardPager(); };
  if ($('cardNext')) $('cardNext').onclick = () => { cardPage += 1; syncCardPager(); };
  function setVoice(id, fallbackLabel) {
    const options = [...$('voice').options];
    let resolvedId = String(id ?? '');
    let opt = options.find(o => o.value === resolvedId);
    if (!opt && fallbackLabel) {
      opt = options.find(o => o.textContent.split(' · ')[0] === fallbackLabel);
      if (opt) resolvedId = opt.value;
    }
    activeVoiceId = resolvedId || '2';
    const label = resolvedId === 'clone' ? '我的声音' : (opt?.textContent.split(' · ')[0] || fallbackLabel);
    $('voicePill').textContent = label || '等待音色';
    for (const button of $('voiceButtons').children) {
      button.setAttribute('aria-pressed', String(button.dataset.voice === resolvedId));
    }
    renderSmartPills();
  }
  function formatSec(ms) {
    return (Math.max(0, ms) / 1000).toFixed(1).replace(/\.0$/, '');
  }
  function updateSmartPillGuide(overrideText, accent = false, autoHideMs = 0) {
    const el = $('smartPillGuide');
    if (!el) return;
    clearTimeout(guideHideTimer);
    if (overrideText) {
      el.textContent = overrideText;
      el.classList.add('visible');
      el.classList.toggle('accent', accent);
      if (autoHideMs > 0) {
        guideHideTimer = setTimeout(() => {
          if (guideFocus === '') { el.classList.remove('visible', 'accent'); el.textContent = ''; }
          else updateSmartPillGuide();
        }, autoHideMs);
      }
      return;
    }
    if (guideFocus === 'clone' && !cloneReady && $('cloneConsent')?.checked) {
      const done = formatSec(cloneCollectedMs);
      const total = formatSec(cloneTargetMs);
      const left = Math.max(1, Math.ceil((cloneTargetMs - cloneCollectedMs) / 1000));
      el.textContent = liveReady
        ? `模仿我：请自然说话录满 ${total} 秒（已录 ${done} / ${total} 秒，还差约 ${left} 秒），录满自动点亮`
        : `模仿我：轻点上方光球接通麦克风，自然说满 ${total} 秒即可模仿你的声音`;
      el.classList.add('visible', 'accent');
      return;
    }
    if (guideFocus === 'lock' && !speakerLockReady && speakerLockArmed) {
      const done = formatSec(speakerLockCollectedMs);
      const total = formatSec(speakerLockTargetMs);
      const left = Math.max(1, Math.ceil((speakerLockTargetMs - speakerLockCollectedMs) / 1000));
      el.textContent = liveReady
        ? `只听我说：请自然说话录满 ${total} 秒（已录 ${done} / ${total} 秒，还差约 ${left} 秒），录满自动点亮并开启`
        : `只听我说：轻点上方光球接通麦克风，自然说满 ${total} 秒即可只响应你的声音`;
      el.classList.add('visible', 'accent');
      return;
    }
    el.classList.remove('visible', 'accent');
    el.textContent = '';
  }
  function renderSmartPills() {
    const lockBtn = $('speakerLockBtn');
    const lockLabel = $('speakerLockLabel');
    if (lockBtn && lockLabel) {
      const lockPct = speakerLockReady ? 100 : Math.min(99, Math.round((speakerLockCollectedMs / Math.max(1000, speakerLockTargetMs)) * 100));
      const lockLeft = Math.max(1, Math.ceil((speakerLockTargetMs - speakerLockCollectedMs) / 1000));
      // NEVER show a misleading lit-up blue border when "只听我说" is NOT actually enabled!
      // Only 3 crystal-clear states: idle (off), learning (recording 5s after user clicked), active (solid blue = truly ON!).
      let state = 'idle';
      let text = '只听我说';
      if (speakerLockReady && speakerLockEnabled) {
        state = 'active';
        text = '只听我说 · 已开';
      } else if (speakerLockArmed && !speakerLockReady) {
        state = 'learning';
        text = speakerLockCollectedMs > 0 ? `只听我说 · 还差 ${lockLeft}秒` : '只听我说 · 需录5秒';
      }
      lockBtn.dataset.state = state;
      lockBtn.style.setProperty('--fill', state === 'learning' ? `${lockPct}%` : (state === 'active' ? '100%' : '0%'));
      lockBtn.setAttribute('aria-pressed', String(speakerLockEnabled && speakerLockReady));
      lockLabel.textContent = text;
    }
    const cloneBtn = $('cloneQuickBtn');
    const cloneLabel = $('cloneQuickLabel');
    if (cloneBtn && cloneLabel) {
      const hasConsent = $('cloneConsent')?.checked;
      const clonePct = cloneReady ? 100 : Math.min(99, Math.round((cloneCollectedMs / Math.max(1000, cloneTargetMs)) * 100));
      const cloneLeft = Math.max(1, Math.ceil((cloneTargetMs - cloneCollectedMs) / 1000));
      let state = 'idle';
      let text = '模仿我';
      if (cloneReady && activeVoiceId === 'clone') {
        state = 'active';
        text = '我的声音';
      } else if (cloneReady) {
        state = 'ready';
        text = '模仿我 · 就绪';
      } else if (hasConsent) {
        state = 'learning';
        text = cloneCollectedMs > 0 ? `模仿我 · 还差 ${cloneLeft}秒` : '模仿我 · 需录5秒';
      }
      cloneBtn.dataset.state = state;
      cloneBtn.style.setProperty('--fill', state === 'learning' ? `${clonePct}%` : (state === 'ready' || state === 'active' ? '100%' : '0%'));
      cloneBtn.setAttribute('aria-pressed', String(cloneReady && activeVoiceId === 'clone'));
      cloneLabel.textContent = text;
    }
    updateSmartPillGuide();
  }
  if ($('speakerLockBtn')) {
    $('speakerLockBtn').onclick = () => {
      if (!speakerLockReady) {
        speakerLockArmed = !speakerLockArmed;
        guideFocus = speakerLockArmed ? 'lock' : (cloneArmed && !cloneReady ? 'clone' : '');
        renderSmartPills();
        if (!speakerLockArmed) updateSmartPillGuide('已取消预约，通话中仍会在后台学习你的声纹', false, 2800);
        return;
      }
      speakerLockEnabled = !speakerLockEnabled;
      guideFocus = '';
      renderSmartPills();
      toggleSpeakerLock?.(speakerLockEnabled);
      updateSmartPillGuide(speakerLockEnabled ? '已开启「只听我说」，将自动过滤旁人声音' : '已关闭「只听我说」，恢复所有人可对话', speakerLockEnabled, 3200);
    };
  }
  if ($('cloneQuickBtn')) {
    $('cloneQuickBtn').onclick = () => {
      if (cloneReady) {
        guideFocus = '';
        const nextVoice = activeVoiceId === 'clone' ? '2' : 'clone';
        chooseVoice(nextVoice);
        updateSmartPillGuide(nextVoice === 'clone' ? '已切换为你的复刻声音说话' : '已切回默认音色小柔', nextVoice === 'clone', 2800);
        return;
      }
      const box = $('cloneConsent');
      if (box && !box.checked) {
        cloneArmed = true;
        guideFocus = 'clone';
        box.checked = true;
        box.dispatchEvent(new Event('change'));
        renderSmartPills();
      } else {
        cloneArmed = false;
        if (guideFocus === 'clone') guideFocus = speakerLockArmed && !speakerLockReady ? 'lock' : '';
        if (box) { box.checked = false; box.dispatchEvent(new Event('change')); }
        renderSmartPills();
        updateSmartPillGuide('已取消五秒声音录入', false, 2400);
      }
    };
  }
  function stopSpeakerPreview() {
    if (previewAudio) {
      try { previewAudio.pause(); } catch {}
      previewAudio = null;
    }
    previewSpeakerId = '';
    for (const btn of document.querySelectorAll('.spkPlayBtn')) {
      btn.dataset.playing = 'false';
      btn.textContent = '▶';
    }
  }
  function playSpeakerPreview(speaker) {
    if (!speaker?.preview_wav_b64) return;
    if (previewSpeakerId === speaker.id && previewAudio) {
      stopSpeakerPreview();
      return;
    }
    stopSpeakerPreview();
    const audio = new Audio(`data:audio/wav;base64,${speaker.preview_wav_b64}`);
    previewAudio = audio;
    previewSpeakerId = speaker.id;
    const btn = document.querySelector(`.spkPlayBtn[data-speaker-id="${CSS.escape(speaker.id)}"]`);
    if (btn) { btn.dataset.playing = 'true'; btn.textContent = '■'; }
    audio.onended = audio.onerror = () => { if (previewAudio === audio) stopSpeakerPreview(); };
    audio.play().catch(() => { if (previewAudio === audio) stopSpeakerPreview(); });
  }
  function syncTranscriptSpeakerLabels(speakers, aliases = {}) {
    const map = new Map(speakers.map(s => [s.id, s.display_label || s.name || s.default_label]));
    const resolveAlias = id => {
      let cur = id;
      const seen = new Set();
      while (aliases && aliases[cur] && !seen.has(cur)) { seen.add(cur); cur = aliases[cur]; }
      return cur;
    };
    for (const el of document.querySelectorAll('#captions .bubble.user[data-speaker-id]')) {
      const canon = resolveAlias(el.dataset.speakerId);
      if (canon !== el.dataset.speakerId) el.dataset.speakerId = canon;
      const label = map.get(canon);
      if (label) el.dataset.speakerLabel = label;
    }
  }
  function renderMeetingSpeakers(speakers, aliases = {}) {
    meetingSpeakers = Array.isArray(speakers) ? speakers : [];
    syncTranscriptSpeakerLabels(meetingSpeakers, aliases);
    const box = $('speakerList');
    if (!box) return;
    const activeInput = document.activeElement?.classList?.contains('spkNameInput') ? document.activeElement : null;
    const focusedSpeakerId = activeInput?.dataset?.speakerId;
    if (!meetingSpeakers.length) {
      box.replaceChildren(element('p', '开麦发言后自动区分说话人，支持听声音填名字。', 'speakerEmpty'));
      return;
    }
    // If user is currently typing a name, preserve that row's input element in place
    if (focusedSpeakerId && box.querySelector(`.spkNameInput[data-speaker-id="${CSS.escape(focusedSpeakerId)}"]`)) {
      for (const spk of meetingSpeakers) {
        const row = box.querySelector(`.speakerRow[data-speaker-id="${CSS.escape(spk.id)}"]`);
        if (row) {
          const playBtn = row.querySelector('.spkPlayBtn');
          if (playBtn) {
            playBtn.disabled = !spk.preview_wav_b64;
            playBtn.onclick = () => playSpeakerPreview(spk);
          }
          const meta = row.querySelector('.spkMeta');
          if (meta) {
            meta.textContent = spk.preview_kind === 'cloned' ? '复刻试听' : (spk.preview_wav_b64 ? '原声片段' : `${spk.utterance_count || 1} 句`);
            meta.classList.toggle('cloned', spk.preview_kind === 'cloned');
          }
        }
      }
      return;
    }
    box.replaceChildren();
    for (let i = 0; i < meetingSpeakers.length; i++) {
      const spk = meetingSpeakers[i];
      const row = element('div', null, 'speakerRow');
      row.dataset.speakerId = spk.id;
      const playBtn = element('button', previewSpeakerId === spk.id ? '■' : '▶', 'spkPlayBtn');
      playBtn.type = 'button';
      playBtn.dataset.speakerId = spk.id;
      playBtn.dataset.playing = String(previewSpeakerId === spk.id);
      playBtn.disabled = !spk.preview_wav_b64;
      playBtn.title = spk.preview_kind === 'cloned'
        ? `试听复刻介绍「你好，我是${spk.default_label}」`
        : (spk.preview_wav_b64 ? `试听${spk.default_label}的原声片段（空闲时将自动生成复刻介绍）` : '正在采集清晰语音片段…');
      playBtn.onclick = () => playSpeakerPreview(spk);

      const input = document.createElement('input');
      input.type = 'text';
      input.className = 'spkNameInput';
      input.dataset.speakerId = spk.id;
      input.maxLength = 24;
      input.placeholder = spk.default_label;
      input.value = spk.name || '';
      input.setAttribute('aria-label', `为${spk.default_label}命名`);
      let lastSent = spk.name || '';
      const commitRename = () => {
        const val = input.value.trim();
        if (val === lastSent) return;
        lastSent = val;
        renameSpeaker?.(spk.id, val);
      };
      input.onblur = commitRename;
      input.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); input.blur(); } };

      const metaLabel = spk.preview_kind === 'cloned' ? '复刻试听' : (spk.preview_wav_b64 ? '原声片段' : `${spk.utterance_count || 1} 句`);
      const meta = element('span', metaLabel, spk.preview_kind === 'cloned' ? 'spkMeta cloned' : 'spkMeta');
      row.append(playBtn, input, meta);

      if (meetingSpeakers.length >= 2) {
        const targetSpk = meetingSpeakers[i === 0 ? 1 : 0];
        const mergeBtn = element('button', '合并', 'spkMergeBtn');
        mergeBtn.type = 'button';
        mergeBtn.title = `将${spk.display_label}归并到${targetSpk.display_label}`;
        mergeBtn.onclick = () => {
          mergeSpeakers?.(spk.id, targetSpk.id);
          showControlToast(`已将 ${spk.display_label} 合并到 ${targetSpk.display_label}`);
        };
        row.append(mergeBtn);
      }
      box.append(row);
    }
  }
  if ($('meetingSummarizeBtn')) {
    $('meetingSummarizeBtn').onclick = () => {
      if (!liveReady) return;
      summarizeMeeting?.();
      showControlToast('正在整理最新会议纪要…');
    };
  }
  function renderControls() {
    const pauseBtn = $('deskPause');
    if (pauseBtn) {
      pauseBtn.disabled = !liveReady || (!paused && !speaking);
      pauseBtn.setAttribute('aria-pressed', String(paused));
      pauseBtn.querySelector('.icPause').hidden = paused;
      pauseBtn.querySelector('.icPlay').hidden = !paused;
      $('deskPauseLabel').textContent = paused ? '继续' : '暂停';
    }
    const sDown = $('speedDown'), sUp = $('speedUp'), sVal = $('speedVal');
    if (sVal) {
      const label = `${Number(speed.toFixed(2))}×`;
      sVal.textContent = label;
      sDown.disabled = !liveReady || speed <= 0.5;
      sUp.disabled = !liveReady || speed >= 2.0;
      sVal.disabled = !liveReady || Math.abs(speed - 1) < 0.01;
    }
    const vDown = $('volDown'), vUp = $('volUp'), vVal = $('volVal');
    if (vVal) {
      const rounded = Math.round(volumeDb);
      vVal.textContent = `${rounded > 0 ? '+' : ''}${rounded} dB`;
      vDown.disabled = !liveReady || rounded <= -18;
      vUp.disabled = !liveReady || rounded >= 16;
    }
  }
  function showControlToast(text) {
    const el = $('ctrlToast');
    if (!el) return;
    el.textContent = text;
    el.classList.add('active');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.classList.remove('active');
      el.textContent = '';
    }, 3200);
  }
  if ($('deskPause')) $('deskPause').onclick = () => { if (liveReady) togglePause?.(!paused); };
  if ($('speedDown')) $('speedDown').onclick = () => {
    const next = Math.max(0.5, Math.round((speed - 0.25) * 100) / 100);
    speed = next; renderControls();
    configureOutput?.({ speed: next });
  };
  if ($('speedUp')) $('speedUp').onclick = () => {
    const next = Math.min(2.0, Math.round((speed + 0.25) * 100) / 100);
    speed = next; renderControls();
    configureOutput?.({ speed: next });
  };
  if ($('speedVal')) $('speedVal').onclick = () => { speed = 1.0; renderControls(); configureOutput?.({ speed: 1.0 }); };
  if ($('volDown')) $('volDown').onclick = () => {
    const next = Math.max(-18, Math.round(volumeDb - 6));
    volumeDb = next; renderControls();
    configureOutput?.({ volume_db: next });
  };
  if ($('volUp')) $('volUp').onclick = () => {
    const next = Math.min(16, Math.round(volumeDb + 6));
    volumeDb = next; renderControls();
    configureOutput?.({ volume_db: next });
  };
  function showScene(id) {
    activeId = id;
    active = scenes[id];
    document.body.dataset.scene = id;
    $('sceneTitle').textContent = (kiosk && active.kioskTitle) || active.title;
    $('sceneDescription').textContent = (kiosk && active.kioskDescription) || active.description;
    $('museumPlate').hidden = id !== 'museum';
    if ($('meetingTools')) $('meetingTools').hidden = id !== 'meeting';
    if (id !== 'meeting') {
      stopSpeakerPreview();
      renderMeetingSpeakers([]);
      if ($('meetingRollingHint')) { $('meetingRollingHint').textContent = '边听边整理'; $('meetingRollingHint').classList.remove('updating'); }
    }
    if ($('meetingSummarizeBtn')) $('meetingSummarizeBtn').disabled = !liveReady || id !== 'meeting';
    $('suggestions').replaceChildren(...active.prompts.map(prompt => {
      const button = element('button', prompt);
      button.type = 'button';
      button.onclick = () => ask(prompt);
      return button;
    }));
    $('cards').replaceChildren(element('p', (kiosk && active.kioskEmpty) || active.empty, 'emptyCards'));
    cardPage = 0;
    syncCardPager();
    for (const button of $('sceneTabs').children) button.setAttribute('aria-pressed', String(button.dataset.scene === id));
    if (kiosk) {
      syncKioskCaptions();
      requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
    }
  }
  for (const button of $('sceneTabs').children) button.onclick = () => {
    if (active === scenes[button.dataset.scene]) return;
    showScene(button.dataset.scene);
    chooseScene();
  };
  function cloneStatus(text, canUse = false, collectedMs, targetMs) {
    $('cloneStatus').textContent = text;
    $('useClone').hidden = !canUse;
    if (typeof targetMs === 'number' && targetMs > 0) cloneTargetMs = targetMs;
    if (typeof collectedMs === 'number') cloneCollectedMs = collectedMs;
    const justReady = canUse && !cloneReady;
    if (canUse) {
      cloneReady = true;
      cloneCollectedMs = cloneTargetMs;
      if (guideFocus === 'clone') guideFocus = '';
    } else if (!$('cloneConsent').checked) {
      cloneReady = false;
      cloneArmed = false;
      cloneCollectedMs = 0;
    }
    renderSmartPills();
    if (justReady) {
      if (cloneArmed) {
        cloneArmed = false;
        chooseVoice('clone');
        updateSmartPillGuide('已录满 5 秒！已自动点亮并切换为你的声音', true, 4200);
      } else {
        updateSmartPillGuide('已录满 5 秒！点一下「模仿我 · 就绪」即可用你的声音聊', true, 4200);
      }
    }
  }
  $('cloneConsent').onchange = () => {
    const enabled = $('cloneConsent').checked;
    const micActive = consent(enabled);
    cloneStatus(enabled ? (micActive ? '请自然说话，将采集五秒清晰语音。' : '授权已开启，接通麦克风后采集五秒清晰语音。') : '复刻授权已关闭。');
  };
  $('useClone').onclick = () => chooseVoice('clone');
  showScene('museum');
  setVoice($('voice').value);
  renderControls();
  return {
    config: () => ({ meeting_mode: activeId === 'meeting', persona: { name: 'Vivic', prompt: active.persona }, instructions: active.knowledge, cards: true, tools: [] }),
    setVoice, cloneStatus,
    setAvailableVoices(voices) {
      if (!Array.isArray(voices) || !voices.length) return;
      renderVoiceButtons(voices);
      setVoice($('voice').value);
    },
    setOutputState(next = {}) {
      if (typeof next.speed === 'number' && Number.isFinite(next.speed)) speed = next.speed;
      if (typeof next.volumeDb === 'number' && Number.isFinite(next.volumeDb)) volumeDb = next.volumeDb;
      if (typeof next.paused === 'boolean') paused = next.paused;
      if (typeof next.speaking === 'boolean') speaking = next.speaking;
      renderControls();
      if (next.toast) showControlToast(next.toast);
    },
    showCard(card, opts = {}) {
      $('cards').querySelector('.emptyCards')?.remove();
      const el = renderCard(card);
      if (opts.cardId) el.dataset.cardId = opts.cardId;
      const existing = opts.replace && opts.cardId
        ? $('cards').querySelector(`.dataCard[data-card-id="${CSS.escape(opts.cardId)}"]`)
        : null;
      if (existing) {
        existing.replaceWith(el);
      } else {
        $('cards').prepend(el);
        while ($('cards').children.length > 40) $('cards').lastChild.remove();
        cardPage = 0;
      }
      syncCardPager();
      if (!existing) $('cards').scrollTop = 0;
    },
    setSpeakerLockState(next = {}) {
      if (typeof next.targetMs === 'number' && next.targetMs > 0) speakerLockTargetMs = next.targetMs;
      if (typeof next.collectedMs === 'number') speakerLockCollectedMs = next.collectedMs;
      if (typeof next.ready === 'boolean') {
        const justBecameReady = next.ready && !speakerLockReady;
        speakerLockReady = next.ready;
        if (next.ready) speakerLockCollectedMs = speakerLockTargetMs;
        if (justBecameReady) {
          if (guideFocus === 'lock') guideFocus = '';
          if (speakerLockArmed) {
            speakerLockArmed = false;
            speakerLockEnabled = true;
            toggleSpeakerLock?.(true);
            renderSmartPills();
            updateSmartPillGuide('已录满 5 秒！已为你开启「只听我说」，将自动过滤电视与旁人声', true, 4200);
            return;
          }
          renderSmartPills();
          return;
        }
      }
      if (typeof next.enabled === 'boolean') speakerLockEnabled = next.enabled;
      renderSmartPills();
    },
    setMeetingSpeakers(speakers, aliases) {
      renderMeetingSpeakers(speakers, aliases);
    },
    setRollingStatus(info = {}) {
      const hint = $('meetingRollingHint');
      if (!hint) return;
      if (info.state === 'updating') {
        hint.textContent = '正在更新纪要…';
        hint.classList.add('updating');
      } else {
        hint.classList.remove('updating');
        hint.textContent = info.count ? `已实时同步 · ${info.count} 句` : '边听边整理';
      }
    },
    setLocalStack(stack) {
      const bar = $('localStack');
      if (!bar) return;
      if (!stack || typeof stack !== 'object') { bar.hidden = true; return; }
      const icons = {
        nvidia: 'img/brands/nvidia.svg',
        sglang: 'img/brands/sglang.svg',
        qwen: 'img/brands/qwen.svg',
      };
      let shown = 0;
      const setItem = (itemId, iconId, textId, value, brand) => {
        const item = $(itemId), icon = $(iconId), label = $(textId);
        if (!item || !label) return;
        if (value) {
          label.textContent = value;
          item.hidden = false;
          shown++;
          if (icon) {
            const src = brand ? icons[brand] : '';
            if (src) { icon.src = src; icon.dataset.brand = brand; icon.hidden = false; }
            else { icon.removeAttribute('src'); icon.hidden = true; }
          }
        } else {
          item.hidden = true;
        }
      };
      setItem('stackGpuItem', 'stackGpuIcon', 'stackGpu', stack.gpu, stack.gpu_brand);
      setItem('stackEngineItem', 'stackEngineIcon', 'stackEngine', stack.engine, stack.engine_brand);
      setItem('stackLlmItem', 'stackLlmIcon', 'stackLlm', stack.llm, stack.llm_brand);
      setItem('stackTtsItem', 'stackTtsIcon', 'stackTts', stack.tts, stack.tts_brand);
      setItem('stackAsrItem', 'stackAsrIcon', 'stackAsr', stack.asr, stack.asr_brand);
      bar.hidden = shown === 0;
    },
    connected() {
      liveReady = true;
      paused = false;
      speaking = false;
      const onDevice = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);
      $('privacy').textContent = onDevice ? '本地运行 · 数据不出设备' : '本地运行 · 私有部署';
      $('privacy').classList.add('connected');
      if ($('meetingSummarizeBtn')) $('meetingSummarizeBtn').disabled = activeId !== 'meeting';
      renderControls();
      renderSmartPills();
    },
    reset() {
      liveReady = false;
      speed = 1;
      volumeDb = 0;
      paused = false;
      speaking = false;
      speakerLockReady = false;
      speakerLockEnabled = false;
      speakerLockArmed = false;
      speakerLockCollectedMs = 0;
      speakerLockTargetMs = 5000;
      cloneReady = false;
      cloneArmed = false;
      cloneCollectedMs = 0;
      cloneTargetMs = 5000;
      guideFocus = '';
      clearTimeout(guideHideTimer);
      stopSpeakerPreview();
      renderMeetingSpeakers([]);
      if ($('meetingRollingHint')) { $('meetingRollingHint').textContent = '边听边整理'; $('meetingRollingHint').classList.remove('updating'); }
      if ($('meetingSummarizeBtn')) $('meetingSummarizeBtn').disabled = true;
      setVoicePopover(false);
      clearTimeout(toastTimer);
      if ($('ctrlToast')) { $('ctrlToast').textContent = ''; $('ctrlToast').classList.remove('active'); }
      $('privacy').classList.remove('connected');
      $('privacy').textContent = '本地运行 · 数据不出设备';
      $('liveLatency').textContent = '— ms';
      $('cloneConsent').checked = false;
      cloneStatus('仅在本次本地通话采集，挂断即清除。');
      if ($('localStack')) $('localStack').hidden = true;
      setVoice($('voice').value);
      renderControls();
      renderSmartPills();
    },
  };
}
