function toggleSidebar() {
  const sidebar = document.getElementById('sidebar');
  const overlay = document.getElementById('overlay');
  
  sidebar.classList.toggle('show');
  overlay.classList.toggle('active');
  
  // Toggle body scroll when sidebar is open
  document.body.classList.toggle('no-scroll', sidebar.classList.contains('show'));
}

document.addEventListener('DOMContentLoaded', function() {
  const menuBtn = document.querySelector('.menu-btn');
  const overlay = document.getElementById('overlay');
  
  // Toggle sidebar when menu button is clicked
  menuBtn.addEventListener('click', toggleSidebar);
  
  // Close sidebar when overlay is clicked
  overlay.addEventListener('click', toggleSidebar);
  
  // Close sidebar when clicking outside on mobile
  document.addEventListener('click', function(event) {
    const sidebar = document.getElementById('sidebar');
    if (sidebar.classList.contains('show') && 
        !event.target.closest('.sidebar') && 
        !event.target.closest('.menu-btn')) {
      toggleSidebar();
    }
  });
  
  // Handle start button click
  const startBtn = document.getElementById('startBtn');
  if (startBtn) {
    startBtn.addEventListener('click', function() {
      document.getElementById('uploadSection').style.display = 'flex';
    });
  }
  
  // Handle form submission
  const uploadForm = document.getElementById('uploadForm');
  if (uploadForm) {
    uploadForm.addEventListener('submit', function(e) {
      e.preventDefault();
      // Handle form submission logic here
      alert('Form submitted!');
      document.getElementById('uploadSection').style.display = 'none';
    });
  }
});
