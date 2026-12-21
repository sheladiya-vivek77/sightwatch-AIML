// REST helpers. Every call resolves to parsed JSON or throws an Error with the server's message.

async function request(method, path, body) {
  const init = { method, headers: {} };
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, init);
  } catch {
    throw new Error('The server is not reachable.');
  }
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    let msg = data && data.detail;
    if (Array.isArray(msg)) msg = msg.map((d) => d.msg || String(d)).join('; ');
    throw new Error(msg || `Request failed (HTTP ${res.status})`);
  }
  return data;
}

const enc = encodeURIComponent;

export const api = {
  get: (path) => request('GET', path),
  post: (path, body = {}) => request('POST', path, body),
  del: (path) => request('DELETE', path),

  saveCamera: (payload) => request('POST', '/api/cameras', payload),
  deleteCamera: (id) => request('DELETE', `/api/cameras/${enc(id)}`),
  reorder: (ids) => request('POST', '/api/cameras/order', { ids }),
  setAi: (id, kind, enabled) => request('POST', `/api/cameras/${enc(id)}/${kind}`, { enabled }),
  playback: (id, action) => request('POST', `/api/cameras/${enc(id)}/playback`, { action }),
  saveCalibration: (id, cal) => request('POST', `/api/cameras/${enc(id)}/calibration`, cal),
  clearCalibration: (id) => request('DELETE', `/api/cameras/${enc(id)}/calibration`),
  settings: (patch) => request('POST', '/api/settings', patch),
  gpuWorker: (patch) => request('POST', '/api/gpu_worker', patch),
  testAlert: () => request('POST', '/api/test_alert'),
  clearAlerts: () => request('DELETE', '/api/alerts'),
  reviewAlert: (eventId, verdict) => request('POST', `/api/alerts/${enc(eventId)}/review`, { verdict }),
  system: () => request('GET', '/api/system'),
};

/** Streams a video file to the server with progress; resolves to {url, filename, bytes}. */
export function uploadVideo(file, onProgress, signal) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `/api/upload_video?filename=${enc(file.name)}`);
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300 && data) resolve(data);
      else reject(new Error((data && data.detail) || `Upload failed (HTTP ${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error('Upload failed: the server is not reachable.'));
    xhr.onabort = () => reject(new Error('Upload cancelled.'));
    if (signal) signal.addEventListener('abort', () => xhr.abort(), { once: true });
    xhr.send(file);
  });
}
