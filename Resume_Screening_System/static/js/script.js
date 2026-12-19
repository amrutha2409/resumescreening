
document.addEventListener("DOMContentLoaded", function () {
    console.log("HireSense website loaded successfully!");

    const buttons = document.querySelectorAll(".primary-button");

    buttons.forEach(function (button) {
        button.addEventListener("mouseenter", function () {
            button.style.transition = "0.3s";
        });
    });
});
