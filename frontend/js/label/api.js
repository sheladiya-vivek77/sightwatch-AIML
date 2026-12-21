// REST client for the labelling studio (/api/label). Calls resolve to JSON or throw Error(message).

const B = '/api/label';
const enc = encodeURIComponent;

async function req(method, path, body) {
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
    const err = new Error(msg || `Request failed (HTTP ${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

const P = (pid) => `${B}/projects/${enc(pid)}`;

export const lapi = {
  projects: () => req('GET', `${B}/projects`),
  create: (name, classes) => req('POST', `${B}/projects`, { name, classes }),
  project: (pid) => req('GET', P(pid)),
  patch: (pid, body) => req('PATCH', P(pid), body),
  remove: (pid) => req('DELETE', P(pid)),
  uploads: () => req('GET', `${B}/uploads`),
  link: (pid, file) => req('POST', `${P(pid)}/items/link`, { file }),
  delItem: (pid, iid) => req('DELETE', `${P(pid)}/items/${enc(iid)}`),
  putSeg: (pid, seg) => req('PUT', `${P(pid)}/segments`, seg),
  delSeg: (pid, sid) => req('DELETE', `${P(pid)}/segments/${enc(sid)}`),
  putFrame: (pid, fr) => req('PUT', `${P(pid)}/frames`, fr),
  exportStart: (pid, opts) => req('POST', `${P(pid)}/export`, opts),
  exportStatus: (pid) => req('GET', `${P(pid)}/export`),
  exportCancel: (pid) => req('POST', `${P(pid)}/export/cancel`),
  exportDelete: (pid, file) => req('DELETE', `${P(pid)}/exports/${enc(file)}`),
  mediaUrl: (pid, iid) => `${P(pid)}/items/${enc(iid)}/media`,
  frameUrl: (pid, iid, f, w = 0) => `${P(pid)}/items/${enc(iid)}/frame?f=${f}${w ? `&w=${w}` : ''}`,
  exportUrl: (pid, file) => `${P(pid)}/exports/${enc(file)}`,
  notebookUrl: `${B}/notebook`,
};

/** Streams one file into the project with progress; resolves to the new item. */
export function uploadFile(pid, file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${P(pid)}/items/upload?filename=${enc(file.name)}`);
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(data);
      else reject(new Error((data && data.detail) || `Upload failed (HTTP ${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error('Upload failed: the server is not reachable.'));
    xhr.send(file);
  });
}
