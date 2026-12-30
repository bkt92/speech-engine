(() => {
  'use strict';

  const SAMPLES = [
    {
      id: 'donglao-bich-tinh',
      mod: 'sd_donglao',
      out: 'donglao',
      voice: 'bich-tinh',
      lang: 'vi',
      badge: { vi: 'VI · Bắc · Nữ', en: 'VI · North · F' },
      accent: 'amber',
      dur: '6.0s',
      file: 'audio/donglao-bich-tinh.mp3',
      text: 'Xin chào! Đây là giọng Bắc Bích Tĩnh từ mô-đun DongLao TTS, chạy hoàn toàn offline bằng thuần Rust.',
      cmd: 'spd-say -o donglao -y bich-tinh "Xin chào! DongLao TTS đang chạy hoàn toàn offline."'
    },
    {
      id: 'donglao-an-duyen',
      mod: 'sd_donglao',
      out: 'donglao',
      voice: 'an-duyen',
      lang: 'vi',
      badge: { vi: 'VI · Nam · Code-switch', en: 'VI · South · Code-switch' },
      accent: 'amber',
      dur: '6.9s',
      file: 'audio/donglao-an-duyen.mp3',
      text: "Chào mọi người, mình là An Duyên giọng miền Nam. Hôm nay let's start the sprint review at nine thirty.",
      cmd: 'spd-say -o donglao -y an-duyen "Xin chào, let\'s start the sprint review at nine thirty."'
    },
    {
      id: 'donglao-ha-ly',
      mod: 'sd_donglao',
      out: 'donglao',
      voice: 'ha-ly',
      lang: 'vi',
      badge: { vi: 'VI · Trung · Nữ', en: 'VI · Central · F' },
      accent: 'amber',
      dur: '5.1s',
      file: 'audio/donglao-ha-ly.mp3',
      text: 'Xin chào các bạn từ miền Trung. Tôi là Hà Ly, có thể đọc tiếng Việt lẫn tiếng Anh tự nhiên.',
      cmd: 'spd-say -o donglao -y ha-ly "Xin chào các bạn từ miền Trung."'
    },
    {
      id: 'donglao-an-hoang',
      mod: 'sd_donglao',
      out: 'donglao',
      voice: 'an-hoang',
      lang: 'vi',
      badge: { vi: 'VI · Bắc · Nam', en: 'VI · North · M' },
      accent: 'amber',
      dur: '6.6s',
      file: 'audio/donglao-an-hoang.mp3',
      text: 'Chào bạn, tôi là An Hoàng. Speech Engine chạy trực tiếp trên CPU mà không cần máy chủ hay Python.',
      cmd: 'spd-say -o donglao -y an-hoang "Speech Engine chạy trực tiếp trên CPU."'
    },
    {
      id: 'donglao-bella-irwin',
      mod: 'sd_donglao',
      out: 'donglao',
      voice: 'bella-irwin',
      lang: 'en',
      badge: { vi: 'EN · Nữ', en: 'EN · Female' },
      accent: 'amber',
      dur: '7.0s',
      file: 'audio/donglao-bella-irwin.mp3',
      text: 'Hello! This is Bella Irwin from DongLao TTS, delivering fast bilingual speech synthesis right on your laptop.',
      cmd: 'spd-say -o donglao -l en -y bella-irwin "Hello from DongLao TTS."'
    },
    {
      id: 'pocket-alba',
      mod: 'sd_pocket',
      out: 'pocket',
      voice: 'Alba',
      lang: 'en',
      badge: { vi: 'EN · Nữ · CC BY 4.0', en: 'EN · Female · CC BY 4.0' },
      accent: 'teal',
      dur: '7.0s',
      file: 'audio/pocket-alba.mp3',
      text: 'Hello! I am Alba, powered by Kyutai Pocket TTS seven million running in pure Rust with instant frame streaming.',
      cmd: 'spd-say -o pocket -y Alba "Hello! Kyutai Pocket TTS 7M is now your system voice."'
    },
    {
      id: 'pocket-marius',
      mod: 'sd_pocket',
      out: 'pocket',
      voice: 'Marius',
      lang: 'en',
      badge: { vi: 'EN · Nam · CC0 1.0', en: 'EN · Male · CC0 1.0' },
      accent: 'teal',
      dur: '6.1s',
      file: 'audio/pocket-marius.mp3',
      text: 'This is Marius speaking. Zero Python, zero ONNX Runtime, and roughly twenty times real time on a laptop CPU.',
      cmd: 'spd-say -o pocket -y Marius "This is Marius speaking with the embedded 7M model."'
    },
    {
      id: 'pocket-caro-davy',
      mod: 'sd_pocket',
      out: 'pocket',
      voice: 'Caro_Davy',
      lang: 'en',
      badge: { vi: 'EN · Nữ · CC0 1.0', en: 'EN · Female · CC0 1.0' },
      accent: 'teal',
      dur: '8.4s',
      file: 'audio/pocket-caro-davy.mp3',
      text: 'Good morning! Pocket TTS embeds nineteen commercial-safe English voices directly inside a single compact binary.',
      cmd: 'spd-say -o pocket -y Caro_Davy "Good morning from Pocket TTS."'
    },
    {
      id: 'pocket-javert',
      mod: 'sd_pocket',
      out: 'pocket',
      voice: 'Javert',
      lang: 'en',
      badge: { vi: 'EN · Nam · CC0 1.0', en: 'EN · Male · CC0 1.0' },
      accent: 'teal',
      dur: '6.2s',
      file: 'audio/pocket-javert.mp3',
      text: 'Speech Dispatcher sends stop, and playback cancels immediately mid-sentence with no lingering buffer.',
      cmd: 'spd-say -o pocket -y Javert "Playback cancels immediately on STOP."'
    },
    {
      id: 'kitten-eleanor',
      mod: 'sd_kitten',
      out: 'kitten',
      voice: 'Eleanor',
      lang: 'en',
      badge: { vi: 'EN · Nữ · 17M ONNX', en: 'EN · Female · 17M ONNX' },
      accent: 'coral',
      dur: '8.2s',
      file: 'audio/kitten-eleanor.mp3',
      text: 'Hello! I am Eleanor from Kitten TTS two Nano. Everything runs locally on CPU with an embedded English dictionary.',
      cmd: 'spd-say -o kitten -y Eleanor "Hello! Kitten TTS Nano version 2 runs offline."'
    },
    {
      id: 'kitten-danny',
      mod: 'sd_kitten',
      out: 'kitten',
      voice: 'Danny',
      lang: 'en',
      badge: { vi: 'EN · Nam · 17M ONNX', en: 'EN · Male · 17M ONNX' },
      accent: 'coral',
      dur: '7.4s',
      file: 'audio/kitten-danny.mp3',
      text: 'Hey there, this is Danny speaking. Seventeen million parameters, ten natural voices, and no internet required.',
      cmd: 'spd-say -o kitten -y Danny "This is Danny speaking with the embedded neural model."'
    }
  ];

  // All 43 embedded voices across sd_donglao (14), sd_pocket (19), sd_kitten (10)
  const VOICES = [
    // sd_donglao (14) — MIT
    { name: 'bich-tinh', mod: 'sd_donglao', out: 'donglao', region: 'vi-bac', gender: 'F', map: 'FEMALE1', license: 'MIT', sample: 'donglao-bich-tinh' },
    { name: 'anh-tram', mod: 'sd_donglao', out: 'donglao', region: 'vi-bac', gender: 'F', map: '—', license: 'MIT' },
    { name: 'an-hoang', mod: 'sd_donglao', out: 'donglao', region: 'vi-bac', gender: 'M', map: 'MALE1', license: 'MIT', sample: 'donglao-an-hoang' },
    { name: 'anh-hien', mod: 'sd_donglao', out: 'donglao', region: 'vi-bac', gender: 'M', map: '—', license: 'MIT' },
    { name: 'an-duyen', mod: 'sd_donglao', out: 'donglao', region: 'vi-nam', gender: 'F', map: 'FEMALE2', license: 'MIT', sample: 'donglao-an-duyen' },
    { name: 'cam-tu', mod: 'sd_donglao', out: 'donglao', region: 'vi-nam', gender: 'F', map: 'CHILD_FEMALE', license: 'MIT' },
    { name: 'anh-trung', mod: 'sd_donglao', out: 'donglao', region: 'vi-nam', gender: 'M', map: 'MALE2', license: 'MIT' },
    { name: 'hieu-tan', mod: 'sd_donglao', out: 'donglao', region: 'vi-nam', gender: 'M', map: 'CHILD_MALE', license: 'MIT' },
    { name: 'ha-ly', mod: 'sd_donglao', out: 'donglao', region: 'vi-trung', gender: 'F', map: 'FEMALE3', license: 'MIT', sample: 'donglao-ha-ly' },
    { name: 'khoi-vi', mod: 'sd_donglao', out: 'donglao', region: 'vi-trung', gender: 'M', map: 'MALE3', license: 'MIT' },
    { name: 'bella-irwin', mod: 'sd_donglao', out: 'donglao', region: 'en', gender: 'F', map: '—', license: 'MIT', sample: 'donglao-bella-irwin' },
    { name: 'lucy-young', mod: 'sd_donglao', out: 'donglao', region: 'en', gender: 'F', map: '—', license: 'MIT' },
    { name: 'ethan-vance', mod: 'sd_donglao', out: 'donglao', region: 'en', gender: 'M', map: '—', license: 'MIT' },
    { name: 'isaac-turner', mod: 'sd_donglao', out: 'donglao', region: 'en', gender: 'M', map: '—', license: 'MIT' },

    // sd_pocket (19) — 6 CC0 1.0 + 13 CC BY 4.0
    { name: 'Alba', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'F', map: 'FEMALE1', license: 'CC BY 4.0', sample: 'pocket-alba' },
    { name: 'Caro_Davy', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'F', map: 'FEMALE2', license: 'CC0 1.0', sample: 'pocket-caro-davy' },
    { name: 'Anna', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'F', map: 'CHILD_FEMALE', license: 'CC BY 4.0' },
    { name: 'Vera', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'F', map: '—', license: 'CC BY 4.0' },
    { name: 'Fantine', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'F', map: 'FEMALE3', license: 'CC BY 4.0' },
    { name: 'Eponine', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'F', map: '—', license: 'CC BY 4.0' },
    { name: 'Azelma', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'F', map: '—', license: 'CC BY 4.0' },
    { name: 'Mary', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'F', map: '—', license: 'CC BY 4.0' },
    { name: 'Jane', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'F', map: '—', license: 'CC BY 4.0' },
    { name: 'Eve', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'F', map: '—', license: 'CC BY 4.0' },
    { name: 'Marius', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'M', map: 'MALE1', license: 'CC0 1.0', sample: 'pocket-marius' },
    { name: 'Javert', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'M', map: 'MALE2', license: 'CC0 1.0', sample: 'pocket-javert' },
    { name: 'Bill_Boerst', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'M', map: 'CHILD_MALE', license: 'CC0 1.0' },
    { name: 'Peter_Yearsley', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'M', map: '—', license: 'CC0 1.0' },
    { name: 'Stuart_Bell', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'M', map: '—', license: 'CC0 1.0' },
    { name: 'Charles', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'M', map: 'MALE3', license: 'CC BY 4.0' },
    { name: 'Paul', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'M', map: '—', license: 'CC BY 4.0' },
    { name: 'George', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'M', map: '—', license: 'CC BY 4.0' },
    { name: 'Michael', mod: 'sd_pocket', out: 'pocket', region: 'en', gender: 'M', map: '—', license: 'CC BY 4.0' },

    // sd_kitten (10) — Apache-2.0
    { name: 'Eleanor', mod: 'sd_kitten', out: 'kitten', region: 'en', gender: 'F', map: 'FEMALE1', license: 'Apache-2.0', sample: 'kitten-eleanor' },
    { name: 'Serena', mod: 'sd_kitten', out: 'kitten', region: 'en', gender: 'F', map: 'FEMALE2', license: 'Apache-2.0' },
    { name: 'Martha', mod: 'sd_kitten', out: 'kitten', region: 'en', gender: 'F', map: 'FEMALE3', license: 'Apache-2.0' },
    { name: 'Grace', mod: 'sd_kitten', out: 'kitten', region: 'en', gender: 'F', map: 'CHILD_FEMALE', license: 'Apache-2.0' },
    { name: 'Iris', mod: 'sd_kitten', out: 'kitten', region: 'en', gender: 'F', map: '—', license: 'Apache-2.0' },
    { name: 'Edith', mod: 'sd_kitten', out: 'kitten', region: 'en', gender: 'F', map: '—', license: 'Apache-2.0' },
    { name: 'Danny', mod: 'sd_kitten', out: 'kitten', region: 'en', gender: 'M', map: 'MALE1', license: 'Apache-2.0', sample: 'kitten-danny' },
    { name: 'Max', mod: 'sd_kitten', out: 'kitten', region: 'en', gender: 'M', map: 'MALE2', license: 'Apache-2.0' },
    { name: 'Otis', mod: 'sd_kitten', out: 'kitten', region: 'en', gender: 'M', map: 'MALE3', license: 'Apache-2.0' },
    { name: 'Vincent', mod: 'sd_kitten', out: 'kitten', region: 'en', gender: 'M', map: 'CHILD_MALE', license: 'Apache-2.0' }
  ];

  const I18N = {
    vi: {
      'nav.modules': 'Modules',
      'nav.listen': 'Nghe thử',
      'nav.voices': 'Giọng đọc',
      'nav.install': 'Cài đặt',
      'nav.apps': 'Ứng dụng',
      'nav.rules': 'Rules',
      'nav.arch': 'Kiến trúc',
      'nav.faq': 'FAQ',
      'hero.eyebrow': 'Speech Dispatcher 0.12+ · Rust Native · Linux',
      'hero.title': 'Giọng đọc TTS <span class="accent-gradient">thuần Rust</span> cho hệ thống Linux của bạn.',
      'hero.lead': 'Năm native output module dùng chung một lõi giao thức Speech Dispatcher 0.12 và đường ống phát âm thanh streaming. Ba engine offline nhúng sẵn model (tiếng Việt + tiếng Anh song ngữ) và hai engine kết nối server Wyoming / OpenAI-compatible.',
      'hero.ctaListen': 'Nghe thử giọng thật',
      'hero.ctaInstall': 'Cài đặt nhanh',
      'hero.ctaRelease': 'Tải bản v1.2.0 ↗',
      'stats.modules': 'native binaries',
      'stats.voices': 'giọng nhúng sẵn',
      'stats.ttfb': 'TTFB (sd_pocket)',
      'stats.deps': 'Python / espeak-ng',
      'common.copy': 'Copy',
      'common.copied': 'Đã copy!',
      'modules.kicker': '5 Native Output Modules',
      'modules.title': 'Một bộ công cụ, năm lựa chọn linh hoạt',
      'modules.subtitle': 'Từ offline thuần Rust không cần thư viện ngoài cho đến multi-server failover qua mạng LAN/Cloud.',
      'modules.modeOffline': 'Offline · Thuần Rust',
      'modules.modeOnnx': 'Offline · ONNX CPU',
      'modules.modeNet': 'HTTP/HTTPS · Failover',
      'modules.modeTcp': 'TCP · Failover',
      'modules.donglao.desc': 'DongLao-TTS v1 nhúng sẵn cho tiếng Việt (Bắc/Nam/Trung) và tiếng Anh code-switching. Không cần Python, C++/ggml hay ONNX Runtime.',
      'modules.pocket.desc': 'Kyutai Pocket TTS 7M REFL (6.9M tham số) trên xn-ptts. Streaming từng frame 80 ms cho độ trễ đầu ra ~10 ms và tốc độ ~22x real-time trên CPU.',
      'modules.kitten.desc': 'KittenTTS 2 Nano 17M ONNX int8 kèm từ điển CMU-Misaki 124.915 từ và chuẩn hóa số/ngày/giờ/tiền tệ tự chứa. Pipeline theo từng câu.',
      'modules.openai.desc': 'Kết nối tới OpenAI, Kokoro-FastAPI, OpenedAI-Speech, Speaches, Edge-TTS-OpenAI, vLLM-Omni. Streaming cả PCM lẫn WAV, dùng OS CA qua rustls.',
      'modules.wyoming.desc': 'Kết nối TCP trực tiếp tới một hoặc nhiều Wyoming TTS server (Piper, NGHI-TTS…). Truy vấn giọng song song khi INIT, tự failover theo thứ tự.',
      'spec.binary': 'Binary',
      'spec.model': 'Model',
      'spec.voices': 'Giọng',
      'spec.runtime': 'Runtime',
      'spec.proto': 'Giao thức',
      'spec.tls': 'Bảo mật',
      'spec.routing': 'Định tuyến',
      'spec.filter': 'Lọc giọng',
      'tbl.module': 'Module',
      'tbl.lang': 'Ngôn ngữ',
      'tbl.size': 'Kích thước',
      'tbl.extDeps': 'Phụ thuộc ngoài',
      'tbl.rate': 'Điều chỉnh tốc độ',
      'tbl.rules': 'Custom Rules',
      'tbl.libcOnly': 'Chỉ libc / libm',
      'tbl.nativeSpeed': 'Native model speed',
      'tbl.serverDep': 'Theo server',
      'tbl.serverSide': 'Theo server',
      'listen.kicker': 'Âm thanh thực tế · 24 kHz → MP3 56 kbps',
      'listen.title': 'Nghe thử trực tiếp từ binary release',
      'listen.subtitle': 'Toàn bộ 11 mẫu âm thanh bên dưới được tổng hợp trực tiếp bởi chính binary release sd_donglao, sd_pocket và sd_kitten trên CPU (chuẩn hóa độ lớn -16 LUFS, không chỉnh sửa).',
      'listen.copyCmd': 'Copy spd-say',
      'filter.all': 'Tất cả (11)',
      'voices.kicker': '43 giọng đọc nhúng sẵn',
      'voices.title': 'Khám phá toàn bộ giọng offline',
      'voices.subtitle': 'Lọc theo module, vùng miền/ngôn ngữ, giới tính, hoặc ánh xạ voice_type của Speech Dispatcher. Tất cả giọng đều có giấy phép rõ ràng (MIT / CC0 / CC BY 4.0 / Apache-2.0).',
      'voices.allMods': 'Tất cả (43)',
      'voices.allLangs': 'Mọi ngôn ngữ / vùng',
      'voices.viBac': 'Tiếng Việt — Bắc',
      'voices.viNam': 'Tiếng Việt — Nam',
      'voices.viTrung': 'Tiếng Việt — Trung',
      'voices.allGenders': 'Nam & Nữ',
      'voices.female': 'Nữ',
      'voices.male': 'Nam',
      'voices.searchPlaceholder': 'Tìm tên giọng...',
      'voices.colVoice': 'Giọng',
      'voices.colMod': 'Module',
      'voices.colLang': 'Ngôn ngữ / Vùng',
      'voices.colGender': 'Giới tính',
      'voices.colMap': 'voice_type',
      'voices.colLicense': 'Giấy phép',
      'voices.colAction': 'Thao tác',
      'voices.play': 'Nghe',
      'voices.showing': 'Đang hiển thị {n} / {total} giọng đọc',
      'voices.empty': 'Không tìm thấy giọng đọc phù hợp với bộ lọc.',
      'install.kicker': 'Trình tạo lệnh & cấu hình',
      'install.title': 'Cài đặt & đăng ký vào Speech Dispatcher',
      'install.subtitle': 'Chọn module bạn cần, kiến trúc CPU và giọng mặc định — công cụ sẽ sinh sẵn lệnh cài đặt, nội dung speechd.conf và lệnh kiểm thử.',
      'install.method': 'Phương thức cài đặt',
      'install.fromSource': 'Build từ source',
      'install.fromRelease': 'Tải GitHub Release',
      'install.arch': 'Kiến trúc CPU',
      'install.pickModules': 'Chọn module cần cài',
      'install.defaultEn': 'Mặc định EN',
      'install.defaultVi': 'Mặc định VI',
      'install.hint': 'Lưu ý: trọng số model (~111 MB assets) được tải tự động từ Hugging Face khi chạy install.sh — không commit vào git.',
      'install.outStep1': '1. Cài đặt binary',
      'install.outStep3': '3. Khởi động lại & kiểm thử',
      'prereq.badge': 'Bước 0 · Yêu cầu nền tảng',
      'prereq.title': 'Cài đặt Speech Dispatcher trước',
      'apps.kicker': 'Hệ sinh thái Linux',
      'apps.title': 'Ứng dụng sử dụng trực tiếp speech-engine',
      'apps.subtitle': 'Mọi phần mềm Linux hỗ trợ speech-dispatcher (libspeechd hoặc spd-say) đều tự động có giọng đọc tiếng Việt & tiếng Anh tự nhiên mà không cần chỉnh mã nguồn.',
      'apps.tagA11y': 'Trợ năng',
      'apps.tagEbook': 'Đọc sách',
      'apps.tagDev': 'Lập trình',
      'apps.tagAuto': 'Tự động hóa',
      'apps.orca': 'Trình đọc màn hình mặc định của GNOME/Linux. Kết hợp hoàn hảo với cơ chế hủy STOP/PAUSE tức thì (703/704) để điều hướng bằng bàn phím cực mượt.',
      'apps.readest': 'Đọc to sách EPUB/PDF dài hàng giờ. Giữ tiến trình pw-play/paplay sống giữa các câu (audio_idle_timeout_ms) kèm micro-fade 5 ms giúp không còn tiếng click/pop.',
      'apps.firefoxTitle': 'Firefox & Trình duyệt web',
      'apps.firefox': 'Trên Linux, Firefox định tuyến window.speechSynthesis thẳng qua Speech Dispatcher — các trang đọc báo, từ điển hay extension Read Aloud dùng ngay giọng offline.',
      'apps.calibre': 'Trình đọc và quản lý thư viện ebook phổ biến. Chọn module Speech Dispatcher để nghe sách tiếng Việt hoặc tiếng Anh hoàn toàn offline trên laptop.',
      'apps.emacs': 'Điều khiển bằng bàn phím, đọc code/tài liệu và phản hồi sự kiện editor qua giao thức Speech Dispatcher 0.12 chuẩn.',
      'apps.cliTitle': 'CLI, Scripts & AI Agents',
      'apps.cli': 'Phát thông báo build xong, đọc tóm tắt từ AI coding agent hoặc cronjob bằng một lệnh duy nhất, không cần mở Python hay server nền.',
      'faq.kicker': 'Hỏi đáp nhanh',
      'faq.title': 'Câu hỏi thường gặp',
      'faq.subtitle': 'Những câu trả lời ngắn gọn, dễ tra cứu cho cả người dùng lẫn công cụ tìm kiếm / AI.',
      'faq.q1': 'speech-engine có cần Python, GPU hay Internet không?',
      'faq.a1': 'Không đối với sd_donglao, sd_pocket và sd_kitten. Cả ba chạy 100% offline trên CPU và không cần Python hay espeak-ng. sd_donglao và sd_pocket là thuần Rust (chỉ cần libc/libm); sd_kitten chỉ cần thư viện libonnxruntime.so.',
      'faq.q2': 'Nên chọn module nào cho tiếng Việt?',
      'faq.a2': 'Chọn sd_donglao. Module nhúng sẵn DongLao-TTS v1 (student-q8_0.gguf, 49.97 MiB) với 10 giọng Việt đủ Bắc/Nam/Trung + 4 giọng Anh; mọi giọng đều hỗ trợ đọc xen kẽ Việt–Anh (code-switching) trong cùng một câu.',
      'faq.q3': 'Module nào nhẹ và nhanh nhất cho tiếng Anh?',
      'faq.a3': 'sd_pocket nhúng Kyutai Pocket TTS 7M REFL với streaming theo từng frame 80 ms, đạt độ trễ đầu ra ~10 ms và tốc độ khoảng 22x thời gian thực trên CPU laptop (Ryzen 5 5500U).',
      'faq.q4': 'Làm sao tự chuyển sang sd_donglao khi đọc tiếng Việt và sd_pocket khi đọc tiếng Anh?',
      'faq.a4': 'Trong ~/.config/speech-dispatcher/speechd.conf, khai báo DefaultModule pocket, LanguageDefaultModule "en" "pocket" và LanguageDefaultModule "vi" "donglao", sau đó chạy systemctl --user restart speech-dispatcher.',
      'faq.q5': 'Có kết nối được với Piper, Kokoro-FastAPI hoặc OpenAI TTS không?',
      'faq.a5': 'Có. Dùng sd_wyoming cho các Wyoming TCP server (Piper, NGHI-TTS…) và sd_openai cho API tương thích OpenAI (POST /v1/audio/speech). Cả hai đều tự pull danh sách giọng song song khi INIT và tự failover theo thứ tự khai báo.',
      'rules.kicker': 'Dùng chung cho sd_donglao · sd_pocket · sd_kitten',
      'rules.title': 'Thử nghiệm cú pháp tts_rules.conf',
      'rules.subtitle': 'Tùy chỉnh cách đọc từ viết tắt, ký hiệu toán tử, regex hoặc hậu xử lý sau bước chuẩn hóa văn bản. Kết quả được mô phỏng trực tiếp trong trình duyệt.',
      'rules.reset': 'Mặc định',
      'rules.inputLabel': 'Văn bản đầu vào',
      'rules.outputLabel': 'Kết quả sau pre-rules → normalizer → post-rules',
      'rules.noMatches': 'Chưa có rule nào khớp với đoạn văn bản này.',
      'arch.kicker': 'Thiết kế hệ thống',
      'arch.title': 'Một lõi giao thức, năm backend độc lập',
      'arch.subtitle': 'Toàn bộ logic giao thức Speech Dispatcher 0.12, hủy tiếng tức thì và streaming âm thanh dùng chung qua trait TtsBackend.',
      'arch.f1t': 'Hủy tiếng tức thì (STOP / PAUSE)',
      'arch.f1d': 'Ngắt ngay tiến trình tổng hợp / I/O mạng và kill tiến trình phát âm thanh, đảm bảo phát đúng một sự kiện 703 STOP hoặc 704 PAUSED.',
      'arch.f2t': 'Phát liên tục không tiếng click',
      'arch.f2d': 'Giữ tiến trình pw-play / paplay sống giữa các câu liên tiếp (audio_idle_timeout_ms) và tự cắt khoảng lặng thừa kèm micro-fade 5 ms.',
      'arch.f3t': 'SSML sạch & stdout an toàn',
      'arch.f3d': 'Tự bỏ thẻ SSML, giải mã XML entities và ghi toàn bộ log debug ra stderr hoặc file riêng để giao thức trên stdout không bao giờ bị lỗi.',
      'footer.license': 'Mã nguồn Rust theo giấy phép kép MIT OR Apache-2.0 — Copyright © 2026 Bùi Khắc Tú (bkt92). Trọng số model và giọng đọc tuân theo giấy phép gốc của từng tác giả.'
    },
    en: {
      'nav.modules': 'Modules',
      'nav.listen': 'Listen',
      'nav.voices': 'Voices',
      'nav.install': 'Install',
      'nav.apps': 'Apps',
      'nav.rules': 'Rules',
      'nav.arch': 'Architecture',
      'nav.faq': 'FAQ',
      'hero.eyebrow': 'Speech Dispatcher 0.12+ · Rust Native · Linux',
      'hero.title': '<span class="accent-gradient">Pure-Rust</span> TTS modules for your Linux desktop.',
      'hero.lead': 'Five native output modules built on a shared Speech Dispatcher 0.12 protocol engine and streaming audio pipeline. Three offline neural engines (Vietnamese + English bilingual) plus Wyoming TCP and OpenAI-compatible HTTP/HTTPS backends.',
      'hero.ctaListen': 'Hear real voices',
      'hero.ctaInstall': 'Quick install',
      'hero.ctaRelease': 'Get v1.2.0 ↗',
      'stats.modules': 'native binaries',
      'stats.voices': 'embedded voices',
      'stats.ttfb': 'TTFB (sd_pocket)',
      'stats.deps': 'Python / espeak-ng',
      'common.copy': 'Copy',
      'common.copied': 'Copied!',
      'modules.kicker': '5 Native Output Modules',
      'modules.title': 'One suite, five flexible backends',
      'modules.subtitle': 'From zero-dependency pure-Rust offline synthesis to multi-server LAN and cloud failover.',
      'modules.modeOffline': 'Offline · Pure Rust',
      'modules.modeOnnx': 'Offline · ONNX CPU',
      'modules.modeNet': 'HTTP/HTTPS · Failover',
      'modules.modeTcp': 'TCP · Failover',
      'modules.donglao.desc': 'Embedded DongLao-TTS v1 for Vietnamese (North/South/Central) and English code-switching. No Python, C++/ggml, or ONNX Runtime.',
      'modules.pocket.desc': 'Kyutai Pocket TTS 7M REFL (6.9M params) on xn-ptts. True 80 ms frame-by-frame streaming delivers ~10 ms TTFB at ~22x real-time on CPU.',
      'modules.kitten.desc': 'KittenTTS 2 Nano 17M ONNX int8 with a 124,915-entry CMU-Misaki lexicon and built-in number/date/time/currency normalizer.',
      'modules.openai.desc': 'Connects to OpenAI, Kokoro-FastAPI, OpenedAI-Speech, Speaches, Edge-TTS-OpenAI, and vLLM-Omni. Streaming PCM/WAV over rustls with OS CAs.',
      'modules.wyoming.desc': 'Connects directly over TCP to one or more Wyoming TTS servers (Piper, NGHI-TTS, etc.) with parallel INIT discovery and ordered failover.',
      'spec.binary': 'Binary',
      'spec.model': 'Model',
      'spec.voices': 'Voices',
      'spec.runtime': 'Runtime',
      'spec.proto': 'Protocol',
      'spec.tls': 'TLS',
      'spec.routing': 'Routing',
      'spec.filter': 'Filtering',
      'tbl.module': 'Module',
      'tbl.lang': 'Languages',
      'tbl.size': 'Binary Size',
      'tbl.extDeps': 'External Deps',
      'tbl.rate': 'Speed Control',
      'tbl.rules': 'Custom Rules',
      'tbl.libcOnly': 'libc / libm only',
      'tbl.nativeSpeed': 'Native model speed',
      'tbl.serverDep': 'Per server',
      'tbl.serverSide': 'Server-side',
      'listen.kicker': 'Real Audio · 24 kHz → 56 kbps MP3',
      'listen.title': 'Hear the actual release binaries',
      'listen.subtitle': 'All 11 clips below were synthesized directly by the compiled sd_donglao, sd_pocket, and sd_kitten release binaries on CPU (loudness-normalized to -16 LUFS, unedited).',
      'listen.copyCmd': 'Copy spd-say',
      'filter.all': 'All (11)',
      'voices.kicker': '43 embedded offline voices',
      'voices.title': 'Explore every built-in voice',
      'voices.subtitle': 'Filter by module, language/region, gender, or Speech Dispatcher voice_type mapping. Every voice ships under a clear permissive license (MIT / CC0 / CC BY 4.0 / Apache-2.0).',
      'voices.allMods': 'All (43)',
      'voices.allLangs': 'All languages / regions',
      'voices.viBac': 'Vietnamese — North',
      'voices.viNam': 'Vietnamese — South',
      'voices.viTrung': 'Vietnamese — Central',
      'voices.allGenders': 'All genders',
      'voices.female': 'Female',
      'voices.male': 'Male',
      'voices.searchPlaceholder': 'Search voice name...',
      'voices.colVoice': 'Voice',
      'voices.colMod': 'Module',
      'voices.colLang': 'Language / Region',
      'voices.colGender': 'Gender',
      'voices.colMap': 'voice_type',
      'voices.colLicense': 'License',
      'voices.colAction': 'Actions',
      'voices.play': 'Play',
      'voices.showing': 'Showing {n} of {total} voices',
      'voices.empty': 'No voices match the current filters.',
      'install.kicker': 'Command & Config Generator',
      'install.title': 'Install & register in Speech Dispatcher',
      'install.subtitle': 'Pick the modules you want, your CPU architecture, and default languages to generate copy-ready install commands, speechd.conf, and smoke tests.',
      'install.method': 'Install method',
      'install.fromSource': 'Build from source',
      'install.fromRelease': 'GitHub Release',
      'install.arch': 'CPU architecture',
      'install.pickModules': 'Modules to install',
      'install.defaultEn': 'Default EN',
      'install.defaultVi': 'Default VI',
      'install.hint': 'Note: pretrained weights (~111 MB assets) are downloaded automatically from Hugging Face by install.sh and are not committed to git.',
      'install.outStep1': '1. Install binaries',
      'install.outStep3': '3. Restart & test',
      'prereq.badge': 'Step 0 · Prerequisite',
      'prereq.title': 'Install Speech Dispatcher first',
      'apps.kicker': 'Linux Ecosystem',
      'apps.title': 'Apps that work out of the box with speech-engine',
      'apps.subtitle': 'Any Linux app speaking to speech-dispatcher (libspeechd or spd-say) immediately gets natural offline Vietnamese and English voices with zero code changes.',
      'apps.tagA11y': 'Accessibility',
      'apps.tagEbook': 'E-books',
      'apps.tagDev': 'Developer',
      'apps.tagAuto': 'Automation',
      'apps.orca': 'Default GNOME/Linux screen reader. Pairs cleanly with instant STOP/PAUSE cancellation (703/704) for responsive keyboard navigation.',
      'apps.readest': 'Reads long EPUB/PDF books aloud. Persistent pw-play/paplay keep-alive (audio_idle_timeout_ms) and 5 ms micro-fades remove pops and clicks between sentences.',
      'apps.firefoxTitle': 'Firefox & Web Browsers',
      'apps.firefox': 'On Linux, Firefox routes window.speechSynthesis through Speech Dispatcher — news sites, dictionaries, and Read Aloud extensions immediately use offline voices.',
      'apps.calibre': 'Popular e-book library and reader. Point Read Aloud to Speech Dispatcher for offline Vietnamese and English listening on your laptop.',
      'apps.emacs': 'Keyboard-driven reading of code, documentation, and editor events over the standard Speech Dispatcher 0.12 protocol.',
      'apps.cliTitle': 'CLI, Scripts & AI Agents',
      'apps.cli': 'Speak build notifications, cron alerts, or AI coding agent summaries with a single command — no Python runtime or background server required.',
      'faq.kicker': 'Quick Answers',
      'faq.title': 'Frequently asked questions',
      'faq.subtitle': 'Concise, structured answers for humans, search engines, and AI assistants.',
      'faq.q1': 'Does speech-engine require Python, a GPU, or internet access?',
      'faq.a1': 'No for sd_donglao, sd_pocket, and sd_kitten. All three run 100% offline on CPU with zero Python or espeak-ng. sd_donglao and sd_pocket are pure Rust (libc/libm only); sd_kitten needs only libonnxruntime.so.',
      'faq.q2': 'Which module should I use for Vietnamese?',
      'faq.a2': 'Use sd_donglao. It embeds DongLao-TTS v1 (student-q8_0.gguf, 49.97 MiB) with 10 Vietnamese voices across North, South, and Central accents plus 4 English voices, supporting Vietnamese-English code-switching in the same sentence.',
      'faq.q3': 'Which module is fastest for English?',
      'faq.a3': 'sd_pocket embeds Kyutai Pocket TTS 7M REFL with 80 ms frame-by-frame streaming, delivering ~10 ms TTFB at ~22x real-time on a Ryzen 5 5500U laptop CPU.',
      'faq.q4': 'How do I route Vietnamese to sd_donglao and English to sd_pocket automatically?',
      'faq.a4': 'In ~/.config/speech-dispatcher/speechd.conf, set DefaultModule pocket, LanguageDefaultModule "en" "pocket", and LanguageDefaultModule "vi" "donglao", then run systemctl --user restart speech-dispatcher.',
      'faq.q5': 'Can I connect self-hosted Piper, Kokoro-FastAPI, or OpenAI TTS?',
      'faq.a5': 'Yes. Use sd_wyoming for Wyoming TCP servers (Piper, NGHI-TTS, etc.) and sd_openai for OpenAI-compatible HTTP/HTTPS APIs (POST /v1/audio/speech). Both discover voices in parallel on INIT and fail over in declaration order.',
      'rules.kicker': 'Shared across sd_donglao · sd_pocket · sd_kitten',
      'rules.title': 'Try the tts_rules.conf syntax',
      'rules.subtitle': 'Customize abbreviations, operators, regex captures, or post-normalization fixes. Output updates live in your browser.',
      'rules.reset': 'Reset',
      'rules.inputLabel': 'Input text',
      'rules.outputLabel': 'Result after pre-rules → normalizer → post-rules',
      'rules.noMatches': 'No rules matched this input.',
      'arch.kicker': 'System Design',
      'arch.title': 'One protocol core, five independent backends',
      'arch.subtitle': 'Speech Dispatcher 0.12 protocol handling, instant cancellation, and streaming audio playback are shared behind the TtsBackend trait.',
      'arch.f1t': 'Instant cancellation (STOP / PAUSE)',
      'arch.f1d': 'Immediately aborts synthesis or network I/O and terminates the audio sink, emitting exactly one 703 STOP or 704 PAUSED event.',
      'arch.f2t': 'Click-free continuous playback',
      'arch.f2d': 'Keeps pw-play / paplay alive across consecutive utterances (audio_idle_timeout_ms) and trims excess silence with 5 ms micro-fades.',
      'arch.f3t': 'Clean SSML & safe stdout',
      'arch.f3d': 'Strips SSML tags, decodes XML entities, and routes diagnostics strictly to stderr or a debug log file so protocol stdout stays clean.',
      'footer.license': 'Rust source code dual-licensed under MIT OR Apache-2.0 — Copyright © 2026 Bùi Khắc Tú (bkt92). Third-party weights and voices keep their original licenses.'
    }
  };

  const DEFAULT_RULES = `# Shared rules (evaluated top-to-bottom)
k8s = Kubernetes
kubectl = cube control
zalo = da lô
=Go = Go language
*-> = to
*=> = maps to
re:\\bPR#(\\d+)\\b = pull request $1
re:\\bv(\\d+)\\.(\\d+)\\.(\\d+)\\b = version $1 point $2 point $3
post:forty-two = forty two`;

  const DISTROS = {
    debian: {
      label: 'Ubuntu / Debian / Linux Mint / Pop!_OS',
      cmd: [
        'sudo apt update',
        'sudo apt install -y speech-dispatcher speech-dispatcher-audio-plugins libspeechd2 pipewire-bin',
        'systemctl --user enable --now speech-dispatcher.socket || systemctl --user enable --now speech-dispatcher',
        'spd-say --version && spd-say "Speech Dispatcher is ready."'
      ].join('\n'),
      note: {
        vi: 'Không cần cài espeak-ng, Python hay pip nếu dùng sd_donglao / sd_pocket. Nếu dùng sd_kitten, cài thêm libonnxruntime.so.1.21 (hoặc trỏ ort_dylib_path trong kitten.conf).',
        en: 'No need to install espeak-ng, Python, or pip for sd_donglao / sd_pocket. For sd_kitten, provide libonnxruntime.so.1.21 (or set ort_dylib_path in kitten.conf).'
      }
    },
    fedora: {
      label: 'Fedora Linux',
      cmd: [
        'sudo dnf install -y speech-dispatcher speech-dispatcher-utils pipewire-utils',
        'systemctl --user enable --now speech-dispatcher.socket || systemctl --user enable --now speech-dispatcher',
        'spd-say --version && spd-say "Speech Dispatcher is ready."'
      ].join('\n'),
      note: {
        vi: 'Lưu ý trên Fedora x86_64: kiểm tra thư mục module của hệ thống (/usr/lib64/speech-dispatcher-modules hoặc /usr/lib/speech-dispatcher-modules) để copy binary đúng vị trí.',
        en: 'Tip on Fedora x86_64: check whether Speech Dispatcher scans /usr/lib64/speech-dispatcher-modules or /usr/lib/speech-dispatcher-modules before placing binaries.'
      }
    },
    arch: {
      label: 'Arch Linux / Manjaro / EndeavourOS',
      cmd: [
        'sudo pacman -S --needed speech-dispatcher pipewire',
        'systemctl --user enable --now speech-dispatcher.socket || systemctl --user enable --now speech-dispatcher',
        'spd-say --version && spd-say "Speech Dispatcher is ready."'
      ].join('\n'),
      note: {
        vi: 'Có thể dùng pipewire (pw-play), pulseaudio (paplay) hoặc alsa-utils (aplay) — tất cả module đều tự động phát hiện trình phát.',
        en: 'Works with pipewire (pw-play), pulseaudio (paplay), or alsa-utils (aplay) — every module auto-detects the available audio sink.'
      }
    },
    opensuse: {
      label: 'openSUSE Tumbleweed / Leap',
      cmd: [
        'sudo zypper install speech-dispatcher pipewire-tools',
        'systemctl --user enable --now speech-dispatcher.socket || systemctl --user enable --now speech-dispatcher',
        'spd-say --version && spd-say "Speech Dispatcher is ready."'
      ].join('\n'),
      note: {
        vi: 'Tương tự Fedora, hãy kiểm tra đường dẫn thư mục speech-dispatcher-modules nếu hệ thống dùng /usr/lib64/.',
        en: 'As on Fedora, verify whether your openSUSE build expects modules under /usr/lib64/speech-dispatcher-modules or /usr/lib/speech-dispatcher-modules.'
      }
    }
  };

  let currentLang = detectInitialLang();
  let currentDistro = 'debian';
  let currentSampleFilter = 'all';
  let currentSampleIdx = 0;
  let voiceModFilter = 'all';
  let installMethod = 'source';

  const audioEl = document.getElementById('audioEl');
  const playerShell = document.querySelector('.player-shell');
  const seekBar = document.getElementById('seekBar');
  const timeCur = document.getElementById('timeCur');
  const timeDur = document.getElementById('timeDur');

  function detectInitialLang() {
    const saved = localStorage.getItem('se_lang');
    if (saved === 'vi' || saved === 'en') return saved;
    return (navigator.language || 'en').toLowerCase().startsWith('vi') ? 'vi' : 'en';
  }

  function t(key) {
    return (I18N[currentLang] && I18N[currentLang][key]) || I18N.en[key] || key;
  }

  function applyLang(lang) {
    currentLang = lang;
    localStorage.setItem('se_lang', lang);
    document.documentElement.lang = lang;
    document.querySelectorAll('[data-lang-btn]').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.langBtn === lang);
    });
    document.querySelectorAll('[data-i18n]').forEach(el => {
      const val = I18N[currentLang]?.[el.dataset.i18n] ?? I18N.en[el.dataset.i18n];
      if (val !== undefined) el.textContent = val;
    });
    document.querySelectorAll('[data-i18n-html]').forEach(el => {
      const val = I18N[currentLang]?.[el.dataset.i18nHtml] ?? I18N.en[el.dataset.i18nHtml];
      if (val !== undefined) el.innerHTML = val;
    });
    document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
      const val = I18N[currentLang]?.[el.dataset.i18nPlaceholder] ?? I18N.en[el.dataset.i18nPlaceholder];
      if (val !== undefined) el.placeholder = val;
    });
    renderSamples();
    updateNowPlayingUI();
    renderVoices();
    renderPrereq();
    renderBuilder();
    runRulesPreview();
  }

  function renderPrereq() {
    const d = DISTROS[currentDistro] || DISTROS.debian;
    const labelEl = document.getElementById('distroLabel');
    const cmdEl = document.getElementById('cmdPrereq');
    const noteEl = document.getElementById('distroNote');
    if (labelEl) labelEl.textContent = d.label;
    if (cmdEl) cmdEl.textContent = d.cmd;
    if (noteEl) noteEl.textContent = d.note[currentLang];
  }

  document.querySelectorAll('[data-distro]').forEach(btn => {
    btn.addEventListener('click', () => {
      currentDistro = btn.dataset.distro;
      document.querySelectorAll('[data-distro]').forEach(b => b.classList.toggle('active', b === btn));
      renderPrereq();
    });
  });

  // Theme
  const savedTheme = localStorage.getItem('se_theme');
  if (savedTheme === 'light' || savedTheme === 'dark') {
    document.documentElement.dataset.theme = savedTheme;
  }
  document.getElementById('themeToggle').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    localStorage.setItem('se_theme', next);
  });

  // Mobile menu
  const mobileBtn = document.getElementById('mobileMenuBtn');
  const mobileNav = document.getElementById('mobileNav');
  mobileBtn.addEventListener('click', () => {
    const open = mobileNav.hidden;
    mobileNav.hidden = !open;
    mobileBtn.setAttribute('aria-expanded', String(open));
  });
  mobileNav.querySelectorAll('a').forEach(a => {
    a.addEventListener('click', () => {
      mobileNav.hidden = true;
      mobileBtn.setAttribute('aria-expanded', 'false');
    });
  });

  // Toast & Clipboard
  let toastTimer = null;
  function showToast(msg) {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 1800);
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    showToast(t('common.copied'));
  }

  document.addEventListener('click', (e) => {
    const copyBtn = e.target.closest('[data-copy]');
    if (copyBtn) {
      copyText(copyBtn.dataset.copy);
      return;
    }
    const targetBtn = e.target.closest('[data-copy-target]');
    if (targetBtn) {
      const target = document.getElementById(targetBtn.dataset.copyTarget);
      if (target) copyText(target.textContent);
    }
  });

  // Audio Player
  function modTagClass(mod) {
    return {
      sd_donglao: 'mod-donglao',
      sd_pocket: 'mod-pocket',
      sd_kitten: 'mod-kitten',
      sd_openai: 'mod-openai',
      sd_wyoming: 'mod-wyoming'
    }[mod] || '';
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return '0:00';
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}:${String(s).padStart(2, '0')}`;
  }

  function updatePlayingStates() {
    const playing = !audioEl.paused && !audioEl.ended;
    const activeId = SAMPLES[currentSampleIdx]?.id;
    playerShell.classList.toggle('is-playing', playing);
    document.querySelectorAll('[data-sample-id]').forEach(el => {
      const isMatch = el.dataset.sampleId === activeId;
      el.classList.toggle('is-current', isMatch);
      el.classList.toggle('is-playing', isMatch && playing);
    });
  }

  function updateNowPlayingUI() {
    const s = SAMPLES[currentSampleIdx];
    if (!s) return;
    const modEl = document.getElementById('nowModule');
    modEl.textContent = s.mod;
    modEl.className = `mod-tag ${modTagClass(s.mod)}`;
    document.getElementById('nowVoice').textContent = s.voice;
    document.getElementById('nowBadge').textContent = s.badge[currentLang];
    document.getElementById('nowTranscript').textContent = `“${s.text}”`;
    document.getElementById('nowCopyCmd').dataset.copy = s.cmd;
    if (!audioEl.src.endsWith(s.file)) {
      audioEl.src = s.file;
      timeCur.textContent = '0:00';
      timeDur.textContent = s.dur;
      seekBar.value = 0;
    }
    updatePlayingStates();
  }

  function playSampleById(id) {
    const idx = SAMPLES.findIndex(s => s.id === id);
    if (idx === -1) return;
    if (idx === currentSampleIdx && audioEl.src.endsWith(SAMPLES[idx].file)) {
      if (audioEl.paused) {
        audioEl.play().catch(() => {});
      } else {
        audioEl.pause();
      }
      return;
    }
    currentSampleIdx = idx;
    updateNowPlayingUI();
    audioEl.play().catch(() => {});
  }

  document.getElementById('playerPlay').addEventListener('click', () => {
    if (audioEl.paused) {
      audioEl.play().catch(() => {});
    } else {
      audioEl.pause();
    }
  });
  document.getElementById('playerPrev').addEventListener('click', () => {
    currentSampleIdx = (currentSampleIdx - 1 + SAMPLES.length) % SAMPLES.length;
    updateNowPlayingUI();
    audioEl.play().catch(() => {});
  });
  document.getElementById('playerNext').addEventListener('click', () => {
    currentSampleIdx = (currentSampleIdx + 1) % SAMPLES.length;
    updateNowPlayingUI();
    audioEl.play().catch(() => {});
  });

  audioEl.addEventListener('play', updatePlayingStates);
  audioEl.addEventListener('pause', updatePlayingStates);
  audioEl.addEventListener('ended', updatePlayingStates);
  audioEl.addEventListener('loadedmetadata', () => {
    timeDur.textContent = formatTime(audioEl.duration);
  });
  audioEl.addEventListener('timeupdate', () => {
    if (Number.isFinite(audioEl.duration) && audioEl.duration > 0) {
      seekBar.value = (audioEl.currentTime / audioEl.duration) * 100;
      timeCur.textContent = formatTime(audioEl.currentTime);
    }
  });
  seekBar.addEventListener('input', () => {
    if (Number.isFinite(audioEl.duration) && audioEl.duration > 0) {
      audioEl.currentTime = (Number(seekBar.value) / 100) * audioEl.duration;
    }
  });

  // Hero quick samples
  document.querySelectorAll('.quick-sample').forEach(el => {
    el.querySelector('.play-circle').addEventListener('click', () => {
      playSampleById(el.dataset.sampleId);
    });
  });

  function renderSamples() {
    const grid = document.getElementById('sampleGrid');
    const filtered = SAMPLES.filter(s => currentSampleFilter === 'all' || s.mod === currentSampleFilter);
    grid.innerHTML = filtered.map(s => `
      <article class="sample-card" data-sample-id="${s.id}">
        <div class="sample-top">
          <button type="button" class="play-circle" data-accent="${s.accent}" aria-label="Play ${s.voice}">
            <svg class="i-play" viewBox="0 0 24 24" width="15" height="15" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
            <svg class="i-pause" viewBox="0 0 24 24" width="15" height="15" fill="currentColor"><path d="M6 5h4v14H6zM14 5h4v14h-4z"/></svg>
          </button>
          <div class="sample-title-box">
            <div class="sample-name">
              <span>${s.voice}</span>
              <span class="mod-tag ${modTagClass(s.mod)}">${s.mod}</span>
            </div>
            <div class="sample-sub">${s.badge[currentLang]}</div>
          </div>
          <div class="eq-bars" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div>
        </div>
        <p class="sample-quote">“${escapeHtml(s.text)}”</p>
        <div class="sample-foot">
          <span>${s.dur} · 24 kHz</span>
          <button type="button" class="btn-chip-copy" data-copy="${escapeAttr(s.cmd)}">${t('common.copy')} spd-say</button>
        </div>
      </article>
    `).join('');

    grid.querySelectorAll('.sample-card').forEach(card => {
      card.querySelector('.play-circle').addEventListener('click', () => {
        playSampleById(card.dataset.sampleId);
      });
    });
    updatePlayingStates();
  }

  document.querySelectorAll('[data-sample-filter]').forEach(btn => {
    btn.addEventListener('click', () => {
      currentSampleFilter = btn.dataset.sampleFilter;
      document.querySelectorAll('[data-sample-filter]').forEach(b => b.classList.toggle('active', b === btn));
      renderSamples();
    });
  });

  // Voice Explorer
  function regionLabel(region) {
    const map = {
      'vi-bac': currentLang === 'vi' ? 'VI · Bắc' : 'VI · North',
      'vi-nam': currentLang === 'vi' ? 'VI · Nam' : 'VI · South',
      'vi-trung': currentLang === 'vi' ? 'VI · Trung' : 'VI · Central',
      'en': 'EN'
    };
    return map[region] || region;
  }

  function licenseClass(lic) {
    if (lic.startsWith('CC0')) return 'lic-cc0';
    if (lic === 'MIT') return 'lic-mit';
    if (lic.startsWith('Apache')) return 'lic-apache';
    return 'lic-ccby';
  }

  function renderVoices() {
    const langVal = document.getElementById('voiceLangFilter').value;
    const genderVal = document.getElementById('voiceGenderFilter').value;
    const q = document.getElementById('voiceSearch').value.trim().toLowerCase();

    const filtered = VOICES.filter(v => {
      if (voiceModFilter !== 'all' && v.mod !== voiceModFilter) return false;
      if (langVal !== 'all' && v.region !== langVal) return false;
      if (genderVal !== 'all' && v.gender !== genderVal) return false;
      if (q && !v.name.toLowerCase().includes(q) && !v.map.toLowerCase().includes(q)) return false;
      return true;
    });

    const tbody = document.getElementById('voiceTableBody');
    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--text-soft);padding:24px;">${t('voices.empty')}</td></tr>`;
    } else {
      tbody.innerHTML = filtered.map(v => {
        const genderText = v.gender === 'F' ? t('voices.female') : t('voices.male');
        const phrase = v.region === 'en' ? `Hello from ${v.name}.` : `Xin chào từ giọng ${v.name}.`;
        const cmd = `spd-say -o ${v.out} -y ${v.name} "${phrase}"`;
        const playBtn = v.sample
          ? `<button type="button" class="btn-chip-copy" data-play-voice="${v.sample}">▶ ${t('voices.play')}</button>`
          : '';
        return `
          <tr>
            <td><code>${v.name}</code></td>
            <td><span class="mod-tag ${modTagClass(v.mod)}">${v.mod}</span></td>
            <td>${regionLabel(v.region)}</td>
            <td>${genderText}</td>
            <td>${v.map === '—' ? '<span style="color:var(--text-soft)">—</span>' : `<code>${v.map}</code>`}</td>
            <td><span class="license-pill ${licenseClass(v.license)}">${v.license}</span></td>
            <td>
              <span class="row-actions">
                ${playBtn}
                <button type="button" class="btn-chip-copy" data-copy="${escapeAttr(cmd)}">spd-say</button>
              </span>
            </td>
          </tr>
        `;
      }).join('');

      tbody.querySelectorAll('[data-play-voice]').forEach(btn => {
        btn.addEventListener('click', () => {
          playSampleById(btn.dataset.playVoice);
          document.getElementById('listen').scrollIntoView({ behavior: 'smooth' });
        });
      });
    }

    document.getElementById('voiceCountNote').textContent =
      t('voices.showing').replace('{n}', String(filtered.length)).replace('{total}', String(VOICES.length));
  }

  document.querySelectorAll('[data-vmod]').forEach(btn => {
    btn.addEventListener('click', () => {
      voiceModFilter = btn.dataset.vmod;
      document.querySelectorAll('[data-vmod]').forEach(b => b.classList.toggle('active', b === btn));
      renderVoices();
    });
  });
  document.getElementById('voiceLangFilter').addEventListener('change', renderVoices);
  document.getElementById('voiceGenderFilter').addEventListener('change', renderVoices);
  document.getElementById('voiceSearch').addEventListener('input', renderVoices);

  // Install & Config Builder
  const archSelect = document.getElementById('archSelect');
  const defaultEnSelect = document.getElementById('defaultEnSelect');
  const defaultViSelect = document.getElementById('defaultViSelect');
  const moduleCheckboxes = [...document.querySelectorAll('.check-grid input[type="checkbox"]')];

  function getSelectedModules() {
    const picked = moduleCheckboxes.filter(cb => cb.checked).map(cb => cb.value);
    return picked.length ? picked : ['donglao'];
  }

  function populateDefaultSelects(mods) {
    const prevEn = defaultEnSelect.value;
    const prevVi = defaultViSelect.value;
    const enOpts = ['pocket', 'kitten', 'donglao', 'openai', 'wyoming'].filter(m => mods.includes(m));
    const viOpts = ['donglao', 'openai', 'wyoming'].filter(m => mods.includes(m));

    defaultEnSelect.innerHTML = enOpts.map(m => `<option value="${m}">${m}</option>`).join('');
    defaultEnSelect.value = enOpts.includes(prevEn) ? prevEn : (enOpts[0] || '');

    defaultViSelect.innerHTML = (viOpts.length ? viOpts : ['']).map(m =>
      m ? `<option value="${m}">${m}</option>` : `<option value="">—</option>`
    ).join('');
    defaultViSelect.value = viOpts.includes(prevVi) ? prevVi : (viOpts[0] || '');
  }

  function renderBuilder() {
    const mods = getSelectedModules();
    populateDefaultSelects(mods);
    const arch = archSelect.value;
    document.getElementById('archGroup').hidden = installMethod !== 'release';

    let installCmd = '';
    if (installMethod === 'source') {
      const steps = mods.length === 5
        ? './scripts/install.sh'
        : mods.map(m => `./scripts/install.sh ${m}`).join('\n');
      installCmd = `git clone https://github.com/bkt92/speech-engine.git\ncd speech-engine\n${steps}`;
    } else {
      const pkg = `speech-engine-v1.2.0-${arch}`;
      const bins = mods.map(m => `sd_${m}`).join(' ');
      const confs = mods.map(m => `config/${m}.conf.example`).join(' ');
      installCmd = [
        `PKG="${pkg}"`,
        `curl -fsSLO "https://github.com/bkt92/speech-engine/releases/download/v1.2.0/\${PKG}.tar.gz"`,
        `tar -xzf "\${PKG}.tar.gz"`,
        `sudo install -Dm755 \${PKG}/{${mods.map(m => `sd_${m}`).join(',')}} /usr/lib/speech-dispatcher-modules/`,
        `mkdir -p ~/.config/speech-dispatcher/modules`,
        `for f in ${confs}; do cp -n "\${PKG}/$f" ~/.config/speech-dispatcher/modules/"$(basename "$f" .example)"; done`,
        `cp -n "\${PKG}/config/tts_rules.conf.example" ~/.config/speech-dispatcher/modules/tts_rules.conf`
      ].join('\n');
      void bins;
    }

    const addLines = mods.map(m => `AddModule "${m.padEnd(7)}" "sd_${m.padEnd(7)}" "${m}.conf"`);
    const enMod = defaultEnSelect.value;
    const viMod = defaultViSelect.value;
    const defLines = [];
    if (enMod) {
      defLines.push('', `DefaultModule ${enMod}`);
      defLines.push(`LanguageDefaultModule "en" "${enMod}"`);
    }
    if (viMod) {
      defLines.push(`LanguageDefaultModule "vi" "${viMod}"`);
    }

    const testLines = ['systemctl --user restart speech-dispatcher', ''];
    if (mods.includes('donglao')) {
      testLines.push('spd-say -o donglao -l vi "Xin chào! DongLao TTS đang chạy hoàn toàn offline."');
    }
    if (mods.includes('pocket')) {
      testLines.push('spd-say -o pocket "Hello! Kyutai Pocket TTS 7M is now your system voice."');
    }
    if (mods.includes('kitten')) {
      testLines.push('spd-say -o kitten "Hello! Kitten TTS Nano version 2 is running locally."');
    }
    if (mods.includes('openai')) {
      testLines.push('spd-say -o openai -L');
    }
    if (mods.includes('wyoming')) {
      testLines.push('spd-say -o wyoming -L');
    }

    document.getElementById('cmdInstall').textContent = installCmd;
    document.getElementById('cmdSpeechd').textContent = [...addLines, ...defLines].join('\n');
    document.getElementById('cmdTest').textContent = testLines.join('\n');
  }

  document.querySelectorAll('[data-install-method]').forEach(btn => {
    btn.addEventListener('click', () => {
      installMethod = btn.dataset.installMethod;
      document.querySelectorAll('[data-install-method]').forEach(b => b.classList.toggle('active', b === btn));
      renderBuilder();
    });
  });
  moduleCheckboxes.forEach(cb => cb.addEventListener('change', renderBuilder));
  archSelect.addEventListener('change', renderBuilder);
  defaultEnSelect.addEventListener('change', renderBuilder);
  defaultViSelect.addEventListener('change', renderBuilder);

  // Rules Playground (mirrors src/text_rules.rs syntax)
  const rulesEditor = document.getElementById('rulesEditor');
  const rulesInput = document.getElementById('rulesInput');
  const rulesOutput = document.getElementById('rulesOutput');
  const rulesTrace = document.getElementById('rulesTrace');
  rulesEditor.value = DEFAULT_RULES;

  function escapeRegex(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }

  function parseRuleLine(raw) {
    const line = raw.trim();
    if (!line || line.startsWith('#') || line.startsWith('[') || !line.includes('=')) return null;
    // Handle leading '=' for case-sensitive whole-word rule
    const eqIdx = line.startsWith('=') ? line.indexOf('=', 1) : line.indexOf('=');
    if (eqIdx === -1) return null;
    let lhs = line.slice(0, eqIdx).trim();
    const rhs = line.slice(eqIdx + 1).trim();
    if (!lhs) return null;

    let stage = 'pre';
    if (lhs.startsWith('post:')) {
      stage = 'post';
      lhs = lhs.slice(5);
    }

    if (lhs.startsWith('re:')) {
      try {
        return { stage, kind: 're', regex: new RegExp(lhs.slice(3), 'g'), rhs, raw: lhs };
      } catch {
        return null;
      }
    }
    if (lhs.startsWith('*')) {
      const lit = lhs.slice(1);
      return lit ? { stage, kind: 'lit', regex: new RegExp(escapeRegex(lit), 'g'), rhs, raw: lhs } : null;
    }
    if (lhs.startsWith('~')) {
      const lit = lhs.slice(1);
      return lit ? { stage, kind: 'cilit', regex: new RegExp(escapeRegex(lit), 'gi'), rhs, raw: lhs } : null;
    }
    if (lhs.startsWith('=')) {
      const w = lhs.slice(1);
      return w ? { stage, kind: 'cword', regex: new RegExp(`\\b${escapeRegex(w)}\\b`, 'g'), rhs, raw: lhs } : null;
    }
    return { stage, kind: 'word', regex: new RegExp(`\\b${escapeRegex(lhs)}\\b`, 'gi'), rhs, raw: lhs };
  }

  function miniNormalize(text) {
    // Lightweight illustrative English number expansion (for demoing pre vs post ordering)
    const small = {
      '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
      '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine',
      '10': 'ten', '42': 'forty-two'
    };
    return text.replace(/\b(\d+)\b/g, (m) => small[m] || m);
  }

  function runRulesPreview() {
    const parsed = rulesEditor.value.split('\n').map(parseRuleLine).filter(Boolean);
    const trace = [];
    let text = rulesInput.value;

    for (const r of parsed.filter(x => x.stage === 'pre')) {
      const next = text.replace(r.regex, r.rhs);
      if (next !== text) {
        trace.push(`pre: ${r.raw} → ${r.rhs}`);
        text = next;
      }
    }
    const afterNorm = miniNormalize(text);
    if (afterNorm !== text) {
      trace.push('normalizer: numbers');
      text = afterNorm;
    }
    for (const r of parsed.filter(x => x.stage === 'post')) {
      const next = text.replace(r.regex, r.rhs);
      if (next !== text) {
        trace.push(`post: ${r.raw} → ${r.rhs}`);
        text = next;
      }
    }

    rulesOutput.textContent = text;
    rulesTrace.innerHTML = trace.length
      ? trace.map(item => `<span class="trace-badge">${escapeHtml(item)}</span>`).join('')
      : `<span class="trace-badge">${t('rules.noMatches')}</span>`;
  }

  rulesEditor.addEventListener('input', runRulesPreview);
  rulesInput.addEventListener('input', runRulesPreview);
  document.getElementById('resetRulesBtn').addEventListener('click', () => {
    rulesEditor.value = DEFAULT_RULES;
    runRulesPreview();
  });
  document.querySelectorAll('[data-rule-preset]').forEach(btn => {
    btn.addEventListener('click', () => {
      rulesInput.value = btn.dataset.rulePreset;
      runRulesPreview();
    });
  });

  // Language buttons
  document.querySelectorAll('[data-lang-btn]').forEach(btn => {
    btn.addEventListener('click', () => applyLang(btn.dataset.langBtn));
  });

  function escapeHtml(str) {
    return str.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  function escapeAttr(str) {
    return escapeHtml(str);
  }

  // Init
  applyLang(currentLang);
})();
