// 公共 API 请求封装
const API = {
  token: localStorage.getItem('token') || '',

  async request(method, path, body = null) {
    const opts = {
      method,
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${this.token}`,
      },
    };
    if (body) opts.body = JSON.stringify(body);
    const resp = await fetch(path, opts);
    if (resp.status === 401) {
      localStorage.removeItem('token');
      window.location.href = '/index.html';
      return null;
    }
    return resp.json();
  },

  get(path) { return this.request('GET', path); },
  post(path, body) { return this.request('POST', path, body); },
  delete(path) { return this.request('DELETE', path); },

  async login(username, password) {
    const resp = await fetch('/api/v1/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    });
    const data = await resp.json();
    if (data.access_token) {
      this.token = data.access_token;
      localStorage.setItem('token', data.access_token);
      return true;
    }
    return false;
  },

  logout() {
    localStorage.removeItem('token');
    window.location.href = '/index.html';
  },
};
