import RFB from '/core/rfb.js';
const view = document.querySelector('#view');
const state = document.querySelector('#state');
const rfb = new RFB(view, 'wss://' + location.host + '/desktop', {wsProtocols: ['binary']});
rfb.scaleViewport = true;
rfb.resizeSession = false;
rfb.background = '#0c1015';
const paste = document.querySelector('#paste');
rfb.addEventListener('connect', () => { state.textContent = 'Connected'; paste.disabled = false; });
rfb.addEventListener('disconnect', () => {
    paste.disabled = true;
    state.innerHTML = '<a href="/">Reconnect</a>';
});
document.querySelector('#full').onclick = () => view.requestFullscreen();

// Keep the browser's native paste gesture. Only the user's explicit paste
// crosses the connection, and the Steam clipboard never travels back.
window.addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && event.code === 'KeyV') {
        event.stopImmediatePropagation();
    }
}, true);
function sendPaste(text) {
    if (!text || paste.disabled) return;
    if (/[^\x20-\x7e\xa0-\xff]/.test(text) || text.length > 1024) {
        state.textContent = 'Paste one line of Latin-1 text, up to 1024 characters';
        return;
    }
    state.textContent = 'Connected';
    rfb.focus();
    // Send printable keysyms directly. Never store secrets on the X clipboard.
    for (const [sym, key] of [[0xffe3,'ControlLeft'], [0xffe4,'ControlRight'],
                              [0xffeb,'MetaLeft'], [0xffec,'MetaRight']]) {
        rfb.sendKey(sym, key, false);
    }
    for (const c of text) rfb.sendKey(c.codePointAt(0));
}
window.addEventListener('paste', event => {
    event.preventDefault();
    sendPaste(event.clipboardData.getData('text/plain'));
});
paste.onclick = async () => {
    try { sendPaste(await navigator.clipboard.readText()); }
    catch { state.textContent = 'Use Ctrl+V or ⌘V'; rfb.focus(); }
};
