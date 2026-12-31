// A link with the class "viewer" shows a picture and leads to the 3D viewer. A click
// opens the viewer in place of the picture; without this script it opens the page.
// With data-auto it opens as soon as it is on screen, but not on a phone, where the
// connection may be slow. Only one is open at a time.
document.addEventListener('DOMContentLoaded', () => {
  let shown = null;

  function show(link, byHand) {
    if (shown) shown.frame.replaceWith(shown.link);
    const frame = document.createElement('iframe');
    frame.className = 'viewer';
    frame.src = link.getAttribute('href').replace('#', '?embed#');
    frame.title = link.querySelector('img').alt;
    frame.allowFullscreen = true;
    link.replaceWith(frame);
    if (byHand) frame.focus();
    shown = { link, frame };
  }

  for (const link of document.querySelectorAll('a.viewer')) {
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      show(link, true);
    });
    if ('auto' in link.dataset && matchMedia('(min-width: 40.01em)').matches &&
        !navigator.connection?.saveData) {
      new IntersectionObserver((entries, observer) => {
        if (!entries.some(e => e.isIntersecting)) return;
        observer.disconnect();
        show(link, false);
      }).observe(link);
    }
  }
});
